"""Mandy Setup: the Windows installer of the Mandy launcher, in the launcher's own look.

One window. It shows where Mandy goes, whether to add a desktop shortcut and what this PC still needs to build
Mandy's runtime (Git, Rust, the C++ Build Tools), then installs:

1. the frozen launcher (Mandy.exe and its _internal folder, shipped inside this exe as mandy-app.zip) into
   %LOCALAPPDATA%\\Programs\\Mandy, for the current user only (no administrator rights);
2. "Mandy" in the Start menu and, if ticked, on the desktop, with Mandy's icon and the launcher's AppUserModelID so
   the taskbar groups its window with the shortcut;
3. an entry in Windows' installed apps (HKCU, Uninstall\\Mandy) whose uninstall runs this exe with --uninstall;
4. the missing dependencies, through winget: Git (updates), Rust and the Visual Studio 2022 C++ Build Tools (Mandy
   builds its runtime on the PC). Only the Build Tools ask Windows for administrator rights. A dependency that does
   not install does not fail the install: it is shown in red, and since it is required the launcher asks for it
   again at start.

    Mandy-Setup.exe              install (the window)
    Mandy-Setup.exe --uninstall  remove Mandy (the window asks first; the repository and settings stay unless ticked)
    python -I tools/mandy_setup.py --preview   the window with a pretend install, changing nothing

Nothing of the game is installed, read or removed. Standard library only. The release workflow
(.github/workflows/release.yml) freezes this file with PyInstaller (--onefile) around the launcher's zip.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import stat
import subprocess
import sys
import threading
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mandy_deps as deps  # noqa: E402 (tools/mandy_deps.py, shared with the launcher)

WINDOWS = sys.platform == "win32"
FROZEN = bool(getattr(sys, "frozen", False))
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = getattr(sys, "_MEIPASS", HERE) if FROZEN else HERE
REPO = os.path.dirname(HERE)

APP_NAME = "Mandy"
APP_ID = "ProjectLeonida.Mandy"         # the launcher's APP_ID: the shortcut and the window must carry the same one
PUBLISHER = "Mandy contributors"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Mandy"
SETUP_EXE = "Mandy-Setup.exe"           # the copy of this installer kept in the install folder, for the uninstall
APP_ZIP = "mandy-app.zip"
PREVIEW_FAIL = False                    # --preview-fail: the pretend install ends with Rust not installed
PREVIEW_NO_WINGET = False               # --preview-no-winget: the pretend install as without winget (direct steps)
PREVIEW_SIG_FAIL = False                # --preview-sig-fail: without winget, Rust's check refuses the file
PREVIEW_STEP_TICKS: dict = {}           # --preview-slow: the pretend Build Tools step lasts long enough to show time               # the frozen launcher's folder, zipped by the release workflow
CREATE_NO_WINDOW = 0x08000000
SHOW_NORMAL = 1                         # Mandy.exe is a window: its shortcut opens it normally

# The launcher's palette (tools/leonida_launcher.py, "the window"); tests/test_mandy_setup.py checks they match.
BG = "#14121f"
PANEL = "#1b1829"
PANEL2 = "#221f33"
RAISED = "#2c2940"
LINE = "#2a2738"
TEXT = "#ecebf3"
MUTED = "#a9a6bd"
FAINT = "#7d7a93"
VIOLET = "#8b5cf6"
PINK = "#ec4899"
OK = "#4cc38a"
WARN = "#d9a441"
DANGER = "#ec5a5f"
FONT = "Segoe UI"
FONT_BOLD = "Segoe UI Semibold"
EDGE = "#46425a"
PILL_W, PILL_H = 250, 60                # the launcher's PLAY pill (draw_button): 250 x 60, Segoe UI 16 bold
WIDTH = 620                             # the window's width; its height follows what it shows


def dark_title_bar(root) -> bool:
    """Windows' dark title bar on a Tk window (DWMWA_USE_IMMERSIVE_DARK_MODE: 20, 19 before Windows 10 20H1).
    The launcher does not do this yet; True when Windows took it."""
    if not WINDOWS:
        return False
    try:
        import ctypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        for attribute in (20, 19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                return True
    except (OSError, AttributeError):
        pass
    return False


def blend(a: str, b: str, f: float) -> str:
    """The colour a fraction `f` of the way from `a` to `b` (#rrggbb), as the launcher's blend."""
    x = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    y = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(p + (q - p) * f) for p, q in zip(x, y))


# ---------------------------------------------------------------- language

I18N_DIR = os.path.join(BUNDLE, "mandy_setup_i18n")
LANGUAGES = ("fr", "es", "pt", "de")
WINDOWS_LANGUAGES = {0x09: "en", 0x0C: "fr", 0x0A: "es", 0x16: "pt", 0x07: "de"}
STRINGS: dict = {}


def t(text: str, **values) -> str:
    """`text` in the window's language, English when it has no translation, with {names} filled in."""
    text = STRINGS.get(text) or text
    return text.format(**values) if values else text


def system_language() -> str:
    """Windows' display language as a two-letter code, else the locale variables; "en" when neither says."""
    if WINDOWS:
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
    return "en"


def load_strings(language: str, folder: str = I18N_DIR) -> dict:
    """mandy_setup_i18n/<language>.json: English text -> translation. {} for English or a file that does not read."""
    if language not in LANGUAGES:
        return {}
    try:
        with open(os.path.join(folder, language + ".json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str) and v}


# ---------------------------------------------------------------- where things go

def default_install_dir(environ=os.environ) -> str:
    base = environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, "Programs", APP_NAME)


def user_data_dir(environ=os.environ) -> str:
    """The launcher's own folder: the repository it fetched (repo) and what it keeps. Kept by the uninstall unless
    the user ticks the box."""
    base = environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, APP_NAME)


def shell_folder(csidl: int) -> str:
    """A Windows shell folder (SHGetFolderPathW): the desktop and Start menu can be moved (OneDrive)."""
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf) != 0:
        raise OSError("SHGetFolderPathW %#x failed" % csidl)
    return buf.value


CSIDL_PROGRAMS = 0x02


def shortcut_paths(desktop: bool, programs_dir: str, desktop_dir: str) -> list[str]:
    paths = [os.path.join(programs_dir, deps.SHORTCUT_NAME)]
    if desktop:
        paths.append(os.path.join(desktop_dir, deps.SHORTCUT_NAME))
    return paths


# ---------------------------------------------------------------- what the PC has (tools/mandy_deps.py, shared)

class Dependency:
    """One tool Mandy needs, as the window shows it: mandy_deps' name, why, about how much it downloads."""

    def __init__(self, key: str, why: str, size_mb: int):
        self.key, self.why, self.size_mb = key, why, size_mb
        self.name = deps.LABELS[key]
        self.winget_id = deps.WINGET_IDS[key]
        self.admin = key in deps.NEEDS_ADMIN


DEPENDENCIES = (
    Dependency(deps.GIT, "Updates Mandy and fetches its folder", 70),
    Dependency(deps.RUST, "Builds Mandy's runtime", 300),
    Dependency(deps.BUILD_TOOLS, "Builds Mandy's runtime (Windows asks for administrator rights)", 5000),
)


def detect(probes=None) -> dict:
    """key -> True when the tool is already there (mandy_deps' probes, the launcher's own)."""
    probes = probes or {deps.GIT: deps.find_git, deps.RUST: deps.find_cargo, deps.BUILD_TOOLS: deps.msvc_present}
    found = {}
    for dep in DEPENDENCIES:
        try:
            found[dep.key] = bool(probes[dep.key]())
        except Exception:  # noqa: BLE001 (a probe that breaks means "not found", the install offers it)
            found[dep.key] = False
    return found


def missing(found: dict) -> list[Dependency]:
    return [dep for dep in DEPENDENCIES if not found.get(dep.key)]


def download_mb(found: dict) -> int:
    return sum(dep.size_mb for dep in missing(found))


def winget_command(winget: str, dep: Dependency) -> list[str]:
    return deps.install_plan([dep.key], winget)[0]


def plan(found: dict, desktop: bool) -> list[tuple[str, str]]:
    """The install's steps, in order: (key, label in the window's language). Mandy first, then each missing tool."""
    steps = [("copy", t("Copy Mandy")),
             ("shortcuts", t("Desktop and Start menu shortcuts") if desktop else t("Start menu shortcut")),
             ("register", t("Add Mandy to Windows' apps"))]
    steps += [(dep.key, t("Install {name}", name=dep.name)) for dep in missing(found)]
    return steps


def _clear_readonly(func, path, _exc) -> None:
    """shutil.rmtree's error hook: Git marks its object and pack files read-only on Windows, which os.remove
    refuses there; clear the flag and retry once (a second failure propagates)."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree_force(path: str) -> None:
    """shutil.rmtree that also removes read-only files (a Git clone's .git/objects on Windows)."""
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_readonly)
    else:
        shutil.rmtree(path, onerror=_clear_readonly)


# ---------------------------------------------------------------- installing

def extract_app(zip_path: str, target: str) -> int:
    """The launcher's folder into `target`, replacing the previous one. Returns its size in bytes."""
    os.makedirs(target, exist_ok=True)
    for name in ("Mandy.exe", "_internal"):
        old = os.path.join(target, name)
        if os.path.isdir(old):
            rmtree_force(old)
        elif os.path.exists(old):
            os.remove(old)
    size = 0
    root = os.path.realpath(target)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            dest = os.path.realpath(os.path.join(target, info.filename))
            if not (dest == root or dest.startswith(root + os.sep)):
                raise ValueError("unsafe path in the archive: " + info.filename)
            size += info.file_size
        z.extractall(target)
    return size


def write_icon(target: str, bundle: str = None) -> str:
    """mandy.ico in the install folder: the bundled one, else made from mandy.png (mandy_deps.png_to_ico)."""
    bundle = bundle or BUNDLE
    dest = os.path.join(target, "mandy.ico")
    shipped = os.path.join(bundle, "mandy.ico")
    if os.path.exists(shipped):
        shutil.copy2(shipped, dest)
        return dest
    for png in (os.path.join(bundle, "mandy.png"), os.path.join(REPO, "assets", "mandy.png")):
        if os.path.exists(png):
            with open(png, "rb") as f:
                data = deps.png_to_ico(f.read())
            with open(dest, "wb") as f:
                f.write(data)
            return dest
    return ""


def registry_values(install_dir: str, version: str, size_bytes: int) -> dict:
    """The installed-apps entry (HKCU\\...\\Uninstall\\Mandy): name -> (value, is_dword)."""
    setup = os.path.join(install_dir, SETUP_EXE)
    return {
        "DisplayName": (APP_NAME, False),
        "DisplayIcon": (os.path.join(install_dir, "mandy.ico"), False),
        "DisplayVersion": (version, False),
        "Publisher": (PUBLISHER, False),
        "InstallLocation": (install_dir, False),
        "UninstallString": ('"%s" --uninstall' % setup, False),
        "QuietUninstallString": ('"%s" --uninstall --quiet' % setup, False),
        "NoModify": (1, True),
        "NoRepair": (1, True),
        "EstimatedSize": (max(1, size_bytes // 1024), True),
    }


def write_registry(values: dict) -> None:
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY, 0, winreg.KEY_SET_VALUE) as key:
        for name, (value, dword) in values.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_DWORD if dword else winreg.REG_SZ, value)


def read_install_dir() -> str:
    """The install folder an earlier install registered; "" when none."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            return str(winreg.QueryValueEx(key, "InstallLocation")[0])
    except (OSError, ImportError):
        return ""


def delete_registry() -> None:
    try:
        import winreg
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except (OSError, ImportError):
        pass


SHORTCUT_TARGET_SCRIPT = "(New-Object -ComObject WScript.Shell).CreateShortcut($env:MANDY_LNK).TargetPath"


def shortcut_target_command(lnk: str) -> tuple[list[str], dict]:
    """The PowerShell run that prints the program `lnk` starts. The path goes in MANDY_LNK: words after -Command are
    pasted into the command text, so $args stays empty there (the uninstall then saw no shortcut as ours)."""
    env = dict(os.environ)
    env["MANDY_LNK"] = lnk
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", SHORTCUT_TARGET_SCRIPT], env


def shortcut_target(lnk: str) -> str:
    """The program a .lnk starts ("" when it does not read)."""
    command, env = shortcut_target_command(lnk)
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60, check=False,
                              stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW if WINDOWS else 0)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def norm(path: str) -> str:
    """A Windows path folded for comparing (case and separators), the same on every OS: ntpath, not os.path, whose
    normcase does not fold case on posix (the tests run there too)."""
    import ntpath
    return ntpath.normcase(ntpath.abspath(path))


def same_path(a: str, b: str) -> bool:
    return bool(a) and bool(b) and norm(a) == norm(b)


def place_shortcut(lnk: str, exe: str, icon: str, create=None, target_of=None) -> str:
    """Mandy's shortcut at `lnk` (mandy_deps.create_shortcut: Mandy's icon and the launcher's AppUserModelID).
    An existing .lnk is replaced only when it already starts our Mandy.exe; someone else's is left alone.
    Returns "made", "replaced" or "kept"."""
    create = create or deps.create_shortcut
    target_of = target_of or shortcut_target
    state = "made"
    if os.path.lexists(lnk):
        if not same_path(target_of(lnk), exe):
            return "kept"
        os.remove(lnk)
        state = "replaced"
    create(lnk, exe, "", os.path.dirname(exe), icon, APP_ID, SHOW_NORMAL)
    return state


def our_shortcuts(paths, exe: str, target_of=None) -> list[str]:
    """The shortcuts among `paths` that start our Mandy.exe: the only ones the uninstall removes."""
    target_of = target_of or shortcut_target
    return [p for p in paths if os.path.lexists(p) and same_path(target_of(p), exe)]


def run_streaming(args, on_line) -> int:
    """`args` without a console window, each output line to `on_line`; the exit code."""
    flags = CREATE_NO_WINDOW if WINDOWS else 0
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", creationflags=flags)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            on_line(line)
    return proc.wait()


def install_dependencies(dependencies, winget: str, runner, report, should_stop=None, recheck=None, direct=None,
                         workdir=None) -> dict:
    """Each tool in `dependencies`, in order: with winget, or without it from its official installer, downloaded and
    checked first (deps.direct_install; report("phase", key, "download" | "verify" | "install") names each step). key -> {"state": "done" | "failed" | "skipped", "cause": text,
    "retry": whether trying again can help}. A failure is reported and the next tool goes on: Mandy's install never
    fails on a dependency (they are required: the launcher asks for them again at start). `should_stop()` true between two tools ends the run
    there, keeping what is done (the rest is "skipped"). `recheck(key)` true after a non-zero exit counts the tool as
    installed (winget says "already installed" with a failure code)."""
    results = {}
    stopped = False
    for dep in dependencies:
        if stopped or (should_stop and should_stop()):
            stopped = True
            results[dep.key] = {"state": "skipped", "cause": t("Not installed: you stopped the install."),
                                "retry": True}
            report("skipped", dep.key, "")
            continue
        report("start", dep.key, "")
        last = [""]

        def on_line(line, key=dep.key):
            last[0] = line
            report("log", key, line)
        if not winget:
            import tempfile
            try:
                code = (direct or deps.direct_install)(
                    dep.key, workdir or os.path.join(tempfile.gettempdir(), "Mandy-tools"), runner, on_line,
                    lambda phase, key=dep.key: report("phase", key, phase))
            except deps.DirectFailure as e:
                cause, retry = direct_failure_cause(e.kind)
                results[dep.key] = {"state": "failed", "cause": cause, "retry": retry}
                report("failed", dep.key, cause)
                continue
            if code == 0 or (recheck and recheck(dep.key)):
                results[dep.key] = {"state": "done", "cause": "", "retry": False}
                report("done", dep.key, "")
            else:
                cause, retry = failure_cause(code, last[0], direct=True)
                results[dep.key] = {"state": "failed", "cause": cause, "retry": retry}
                report("failed", dep.key, cause)
            continue
        try:
            code = runner(winget_command(winget, dep), on_line)
        except OSError:
            code = None
        if code == 0 or (code is not None and recheck and recheck(dep.key)):
            results[dep.key] = {"state": "done", "cause": "", "retry": False}
            report("done", dep.key, "")
        else:
            cause, retry = failure_cause(code, last[0])
            results[dep.key] = {"state": "failed", "cause": cause, "retry": retry}
            report("failed", dep.key, cause)
    return results


def direct_failure_cause(kind: str) -> tuple[str, bool]:
    """Without winget, a tool whose official installer did not run (deps.DirectFailure): in plain words, and
    whether trying again can help."""
    if kind == "signature":
        return t("Invalid signature: the file was not run. Trying again downloads a fresh copy."), True
    if kind == "start":
        return t("Windows did not start the installer."), True
    return t("No connection: try again when you are online."), True


def failure_cause(code, last_line: str, winget_present: bool = True, direct: bool = False) -> tuple[str, bool]:
    """A failed tool in plain words, and whether trying again can help, from the exit code (winget's, or `direct`:
    the official installer's) and its last line."""
    line = (last_line or "").lower()
    if not winget_present:
        return t("winget is not on this PC: this tool is required, the launcher asks for it again "
                 "at start."), False
    if direct:
        if code in (1223, 1602) or "1223" in line or "cancel" in line:
            return t("Windows' administrator prompt was declined."), True
        return t("The installer stopped with code {code}.", code=code), True
    if code is None:
        return t("winget could not be started."), False
    if "1223" in line or "cancel" in line or "denied" in line:
        return t("Windows' administrator prompt was declined."), True
    if "no package found" in line or "no applicable" in line:
        return t("winget did not find this package."), False
    if "0x8007" in line or "download" in line or "network" in line or "internet" in line:
        return t("The download failed: check the connection."), True
    return t("winget stopped with code {code}.", code=code), True


def phase_text(key: str, phase: str) -> str:
    """Without winget, the step running named by its phase: download, signature check, install."""
    dep = next((d for d in DEPENDENCIES if d.key == key), None)
    if not dep:
        return ""
    texts = {"download": t("Downloading {name}…", name=dep.name),
             "verify": t("Checking {name}'s signature…", name=dep.name),
             "install": t("Installing {name}…", name=dep.name)}
    return texts.get(phase, "")


def step_text(key: str) -> str:
    """The step running now, named ("Installing Rust..." rather than "Working")."""
    names = {"copy": t("Copying Mandy…"), "shortcuts": t("Making the shortcuts…"),
             "register": t("Adding Mandy to Windows' apps…")}
    if key in names:
        return names[key]
    dep = next((d for d in DEPENDENCIES if d.key == key), None)
    return t("Installing {name}…", name=dep.name) if dep else ""


def elapsed_text(seconds: float) -> str:
    """How long a step has been running, shown from 10 s on: "42 s", "3 min 12 s"; "" before."""
    seconds = int(seconds)
    if seconds < 10:
        return ""
    if seconds < 60:
        return t("{s} s", s=seconds)
    return t("{m} min {s} s", m=seconds // 60, s=seconds % 60)


def changes_line(folder: str, desktop: bool, needed) -> str:
    """What the install changes on the PC, in one line, shown before Install."""
    where = t("Start menu and desktop shortcuts") if desktop else t("a Start menu shortcut")
    tools = ", ".join(dep.name for dep in needed)
    if tools:
        return t("On this PC: Mandy in {folder}, {shortcuts}, an entry in Windows' apps, and {tools} through winget.",
                 folder=folder, shortcuts=where, tools=tools)
    return t("On this PC: Mandy in {folder}, {shortcuts} and an entry in Windows' apps.", folder=folder,
             shortcuts=where)


def summary(results: dict) -> dict:
    """The end of an install: how many of Mandy + its tools are in, and each one that is not, with why."""
    failed = [(dep, results[dep.key]) for dep in DEPENDENCIES if dep.key in results
              and results[dep.key]["state"] != "done"]
    total = 1 + len(results)                     # Mandy itself, then each tool it tried
    return {"total": total, "ok": total - len(failed), "failed": failed}


def retry_plan(results: dict) -> list:
    """The tools a retry installs: only the ones that are not in (failed or skipped), in order."""
    return [dep for dep in DEPENDENCIES if dep.key in results and results[dep.key]["state"] != "done"]


def retry_label(plan_: list) -> str:
    if len(plan_) == 1:
        return t("Retry {name}", name=plan_[0].name)
    return t("Retry {n} tools", n=len(plan_))


def uninstall_items(install_dir: str, shortcuts) -> list[str]:
    """Exactly what the uninstall removes (the launcher's own folder is the separate box)."""
    return [install_dir] + list(shortcuts) + [t("Mandy's entry in Windows' apps")]


# ---------------------------------------------------------------- removing

def uninstall_targets(install_dir: str, shortcuts: list[str], delete_data: bool, environ=os.environ) -> list[str]:
    """What the uninstall removes: the install folder and the shortcuts we made; the launcher's own folder (its
    repository and settings) only when the user ticked it. Never the game's folder, never anything else."""
    targets = [install_dir] + list(shortcuts)
    if delete_data:
        targets.append(user_data_dir(environ))
    return targets


def uninstall(install_dir: str, candidates, delete_data: bool, target_of=None, remove=None,
              environ=os.environ) -> tuple[list[str], list[str]]:
    """Mandy off this PC: (the shortcuts removed, the paths that could not be removed). The shortcuts that start our
    Mandy.exe are found FIRST, while the install folder is still there, then everything goes."""
    exe = os.path.join(install_dir, "Mandy.exe")
    shortcuts = our_shortcuts(candidates, exe, target_of)
    left = (remove or remove_paths)(uninstall_targets(install_dir, shortcuts, delete_data, environ))
    return shortcuts, left


def shortcut_candidates() -> list[str]:
    """Where the install puts Mandy.lnk: the Start menu's Programs and the desktop."""
    found = []
    if WINDOWS:
        try:
            found.append(os.path.join(shell_folder(CSIDL_PROGRAMS), deps.SHORTCUT_NAME))
        except OSError:
            pass
        found.append(os.path.join(deps.desktop_dir(), deps.SHORTCUT_NAME))
    return found


TEMP_UNINSTALLER = "Mandy-Uninstall.exe"
DETACHED_PROCESS = 0x00000008


def temp_uninstaller(environ=os.environ) -> str:
    """The copy of the installer the uninstall runs from (the install folder cannot remove the exe it runs)."""
    return os.path.join(environ.get("TEMP") or os.path.expanduser("~"), TEMP_UNINSTALLER)


def delete_later_command(path: str) -> str:
    """cmd's line that waits ~2 s (the exe has exited by then) and deletes `path`."""
    return 'cmd /c ping -n 3 127.0.0.1 >nul & del /f /q "%s"' % path


def delete_later(path: str) -> None:
    """Delete `path` (this running exe) once it has exited: a detached cmd, else at the next reboot."""
    try:
        subprocess.Popen(delete_later_command(path), creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS,
                         close_fds=True)
        return
    except OSError:
        pass
    try:
        import ctypes
        ctypes.windll.kernel32.MoveFileExW(path, None, 4)   # MOVEFILE_DELAY_UNTIL_REBOOT
    except (OSError, AttributeError):
        pass


def clean_leftover(running: str, environ=os.environ) -> bool:
    """An old temp uninstaller a past run left: removed, unless it is the exe running now. True when removed."""
    old = temp_uninstaller(environ)
    if not os.path.exists(old) or same_path(old, running):
        return False
    try:
        os.remove(old)
        return True
    except OSError:
        return False


def remove_paths(paths) -> list[str]:
    """Remove each path; the ones that could not be removed."""
    left = []
    for path in paths:
        try:
            if os.path.isdir(path):
                rmtree_force(path)
            elif os.path.exists(path):
                os.remove(path)
        except OSError:
            left.append(path)
    return left


# ---------------------------------------------------------------- the window

def version() -> str:
    try:
        with open(os.path.join(BUNDLE, "setup_version.txt"), encoding="utf-8") as f:
            return f.read().strip() or "dev"
    except OSError:
        return "dev"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:   # before any window: the usage, then out (no Tk on a headless runner)
        print(__doc__)
        return 0
    STRINGS.update(load_strings(system_language()))
    if FROZEN:
        clean_leftover(sys.executable)
    preview = "--preview" in argv
    if "--uninstall" in argv:
        return uninstall_main(quiet="--quiet" in argv, preview=preview)
    global PREVIEW_FAIL, PREVIEW_NO_WINGET, PREVIEW_SIG_FAIL
    PREVIEW_FAIL = "--preview-fail" in argv
    PREVIEW_NO_WINGET = "--preview-no-winget" in argv or "--preview-sig-fail" in argv
    PREVIEW_SIG_FAIL = "--preview-sig-fail" in argv
    if "--preview-slow" in argv:
        PREVIEW_STEP_TICKS[deps.BUILD_TOOLS] = 60
    missing_all = "--preview-missing" in argv   # the preview as on a PC that has none of the tools
    window = SetupWindow(preview=preview or missing_all, missing_all=missing_all)
    if window.preview and "--preview-start" in argv:   # the pretend install shown at once (screenshots)
        window.root.after(500, window.start)
    return window.run()


def uninstall_main(quiet: bool, preview: bool = False) -> int:
    install_dir = read_install_dir() or default_install_dir()
    temp = temp_uninstaller()
    # The running exe sits in the folder it removes: run from a copy in %TEMP% instead.
    if FROZEN and not preview and same_path(os.path.dirname(sys.executable), install_dir):
        shutil.copy2(sys.executable, temp)
        subprocess.Popen([temp, "--uninstall"] + (["--quiet"] if quiet else []), close_fds=True)
        return 0
    try:
        if quiet:
            uninstall(install_dir, shortcut_candidates(), False)
            delete_registry()
            return 0
        window = UninstallWindow(install_dir, preview=preview)
        if preview and "--preview-start" in sys.argv:
            window.root.after(500, window.start)
        return window.run()
    finally:
        if FROZEN and same_path(sys.executable, temp):
            delete_later(temp)


class Window:
    """A window in the launcher's look: its root, Mandy's icon and logo, and the widgets both pages use."""

    def __init__(self, title: str, preview: bool = False):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk, self.preview = tk, ttk, preview
        if WINDOWS:
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except (OSError, AttributeError):
                pass
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.scale = self.root.winfo_fpixels("1i") / 96.0
        dark_title_bar(self.root)
        ico = os.path.join(BUNDLE, "mandy.ico")
        png = os.path.join(BUNDLE, "mandy.png") if os.path.exists(os.path.join(BUNDLE, "mandy.png")) \
            else os.path.join(REPO, "assets", "mandy.png")
        try:
            if os.path.exists(ico):
                self.root.iconbitmap(ico)
            self.logo = tk.PhotoImage(file=png)
            factor = max(1, self.logo.width() // self.px(56))
            self.logo = self.logo.subsample(factor, factor)
            self.root.iconphoto(True, self.logo)
        except (tk.TclError, OSError):
            self.logo = None
        self.events: queue.Queue = queue.Queue()

    def px(self, n: float) -> int:
        return int(round(n * getattr(self, "scale", 1.0)))

    # -- widgets in the launcher's look

    def label(self, parent, text, fg=TEXT, size=10, bold=False, bg=None, **kw):
        kw.setdefault("anchor", "w")
        kw.setdefault("justify", "left")
        return self.tk.Label(parent, text=text, fg=fg, bg=bg or parent["bg"], font=(FONT_BOLD if bold else FONT, size),
                             **kw)

    def secondary(self, parent, text, command):
        b = self.tk.Label(parent, text=text, bg=RAISED, fg=TEXT, font=(FONT, 9), padx=self.px(12), pady=self.px(5),
                          cursor="hand2")
        b.bind("<Button-1>", lambda _e: command())
        b.bind("<Enter>", lambda _e: b.configure(bg=blend(RAISED, "#ffffff", 0.08)))
        b.bind("<Leave>", lambda _e: b.configure(bg=RAISED))
        return b

    def pill(self, parent, text, command):
        """The launcher's PLAY pill (draw_button): 250 x 60, one-pixel vertical lines from violet to pink cut to
        round ends, its label in capitals. No play mark, as on the launcher's PLAY."""
        tk = self.tk
        text = text.upper()
        w, h = self.px(PILL_W), self.px(PILL_H)
        canvas = tk.Canvas(parent, width=w, height=h + self.px(4), bg=parent["bg"], highlightthickness=0,
                           cursor="hand2")
        lines, r = [], h / 2
        for i in range(w):
            cx = i + 0.5
            if cx < r:
                dy = r - (r * r - (r - cx) ** 2) ** 0.5
            elif cx > w - r:
                dy = r - (r * r - (cx - (w - r)) ** 2) ** 0.5
            else:
                dy = 0
            lines.append(canvas.create_line(i, self.px(2) + dy, i, self.px(2) + h - dy))
        canvas.create_text(w // 2, self.px(2) + h // 2, text=text, fill="#ffffff", font=(FONT, 16, "bold"))
        state = {"hover": False, "enabled": True}

        def paint():
            left, right = (VIOLET, PINK) if state["enabled"] else (RAISED, RAISED)
            if state["hover"] and state["enabled"]:
                left, right = blend(left, "#ffffff", 0.15), blend(right, "#ffffff", 0.15)
            last = max(1, len(lines) - 1)
            for i, item in enumerate(lines):
                canvas.itemconfigure(item, fill=blend(left, right, i / last))

        def hover(inside):
            state["hover"] = inside
            paint()

        canvas.bind("<Enter>", lambda _e: hover(True))
        canvas.bind("<Leave>", lambda _e: hover(False))
        def release(event):
            # On the release, inside the pill: a first click works even when the window did not have the focus
            # (the end screen's Launch Mandy needed two clicks when the press only focused the window).
            inside = 0 <= event.x <= canvas.winfo_width() and 0 <= event.y <= canvas.winfo_height()
            if state["enabled"] and inside:
                command()
        canvas.bind("<ButtonRelease-1>", release)
        canvas.set_enabled = lambda on: (state.update(enabled=on), paint(),
                                         canvas.configure(cursor="hand2" if on else ""))
        paint()
        return canvas

    def dot(self, parent, colour):
        """The state of a row: the only place its colour shows (green done, violet now, grey waiting, red failed)."""
        c = self.tk.Canvas(parent, width=self.px(8), height=self.px(8), bg=parent["bg"], highlightthickness=0)
        c.item = c.create_oval(0, 0, self.px(8), self.px(8), fill=colour, outline="")
        return c

    def status(self, parent, text=""):
        """A row's state in words, one style for all: muted, right-aligned."""
        return self.label(parent, text, fg=MUTED, size=9, anchor="e", justify="right")

    def panel(self, parent, title):
        tk, px = self.tk, self.px
        # The launcher's card: PANEL with a one-pixel LINE border, square corners, 16 px inside.
        outer = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        outer.pack(fill="x", pady=(0, px(16)))
        inner = tk.Frame(outer, bg=PANEL, padx=px(16), pady=px(16))
        inner.pack(fill="x")
        self.label(inner, title, size=10, bold=True).pack(anchor="w", pady=(0, px(8)))
        return inner

    def fit(self):
        """The window's height follows what it shows (no empty band under the last line)."""
        self.root.update_idletasks()
        self.root.geometry("")

    def clear_body(self):
        for child in self.body.winfo_children():
            child.destroy()

    def header(self, title: str, subtitle: str):
        tk, px = self.tk, self.px
        self.root.minsize(px(WIDTH), 1)
        self.root.maxsize(px(WIDTH), 10000)
        head = tk.Frame(self.root, bg=BG, padx=px(28), pady=px(24))
        head.pack(fill="x")
        if self.logo is not None:
            # Square corners, as the launcher's cards (radius 0).
            tk.Label(head, image=self.logo, bg=BG, bd=0).pack(side="left", padx=(0, px(16)))
        titles = tk.Frame(head, bg=BG)
        titles.pack(side="left", fill="x")
        self.label(titles, title, size=18, bold=True).pack(anchor="w")
        self.label(titles, subtitle, fg=MUTED, size=9).pack(anchor="w")
        self.body = tk.Frame(self.root, bg=BG, padx=px(28), pady=0)
        self.body.pack(fill="both", expand=True, pady=(0, px(24)))

    def check(self, parent, text, variable):
        """A check box drawn like the launcher's controls: a 16 px square, violet with a white tick when on."""
        tk, px = self.tk, self.px
        row = tk.Frame(parent, bg=parent["bg"], cursor="hand2")
        size = px(16)
        box = tk.Canvas(row, width=size, height=size, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        box.pack(side="left", padx=(0, px(8)))
        label = self.label(row, text, size=10, cursor="hand2")
        label.pack(side="left")

        def draw(*_):
            box.delete("all")
            if variable.get():
                box.create_rectangle(0, 0, size - 1, size - 1, fill=VIOLET, outline=VIOLET)
                box.create_line(size * 0.22, size * 0.52, size * 0.42, size * 0.72, size * 0.78, size * 0.30,
                                fill="#ffffff", width=max(2, px(2)), capstyle="round", joinstyle="round")
            else:
                box.create_rectangle(0, 0, size - 1, size - 1, fill=PANEL2, outline=EDGE)

        for widget in (row, box, label):
            widget.bind("<Button-1>", lambda _e: variable.set(not variable.get()))
        variable.trace_add("write", draw)
        draw()
        return row

    def run(self) -> int:
        self.root.mainloop()
        return 0

class SetupWindow(Window):
    """The one-page installer. Built only when shown: the pure functions above are what the tests read."""

    def __init__(self, preview: bool = False, missing_all: bool = False):
        super().__init__(t("Mandy Setup"), preview)
        tk = self.tk
        self.install_dir = tk.StringVar(value=read_install_dir() or default_install_dir())
        self.desktop = tk.BooleanVar(value=True)
        self.found = {dep.key: False for dep in DEPENDENCIES} if missing_all else detect()
        self.winget = "" if PREVIEW_NO_WINGET else (deps.find_winget() or ("winget" if preview else ""))
        self.build()

    # -- the page

    def build(self):
        self.header(t("Install Mandy"), t("The launcher for your own copy. Unofficial."))
        self.show_choices()

    def show_choices(self):
        tk, px = self.tk, self.px
        self.clear_body()
        where = self.panel(self.body, t("Install folder"))
        row = tk.Frame(where, bg=PANEL)
        row.pack(fill="x")
        self.label(row, "", fg=MUTED, size=9, textvariable=self.install_dir).pack(side="left", fill="x", expand=True)
        self.secondary(row, t("Change"), self.choose_folder).pack(side="right")
        self.check(where, t("Desktop shortcut"), self.desktop).pack(anchor="w", pady=(px(12), 0))

        deps = self.panel(self.body, t("What this PC needs"))
        self.label(deps, t("Mandy builds its runtime on your PC: it needs these tools once."), fg=MUTED, size=9
                   ).pack(anchor="w", pady=(0, px(8)))
        for dep in DEPENDENCIES:
            have = self.found.get(dep.key)
            line = tk.Frame(deps, bg=PANEL)
            line.pack(fill="x", pady=px(4))
            self.dot(line, OK if have else VIOLET).pack(side="left", padx=(0, px(12)), anchor="n", pady=px(8))
            status = t("Installed") if have else t("Will be installed (about {size})", size=self.size_text(
                dep.size_mb))
            self.status(line, status).pack(side="right", anchor="n", pady=(px(4), 0))
            names = tk.Frame(line, bg=PANEL)
            names.pack(side="left", fill="x", expand=True)
            self.label(names, dep.name, size=10).pack(anchor="w")
            self.label(names, t(dep.why), fg=FAINT, size=8).pack(anchor="w")
        total = download_mb(self.found)
        note = t("Nothing to download: this PC has everything.") if not total else \
            t("About {size} to download. Only the Build Tools ask Windows for administrator rights.",
              size=self.size_text(total))
        if total and not self.winget:
            note = t("winget is not on this PC: Mandy downloads each tool's official installer and checks its "
                     "signature before running it.")
        self.label(deps, note, fg=MUTED, size=9,
                   wraplength=px(520)).pack(anchor="w", pady=(px(8), 0))
        self.changes = self.label(self.body, "", fg=MUTED, size=9, wraplength=px(560))
        self.changes.pack(anchor="w", pady=(0, px(8)))

        def show_changes(*_):
            self.changes.configure(text=changes_line(self.install_dir.get(), self.desktop.get(),
                                                     missing(self.found)))
        self.install_dir.trace_add("write", show_changes)
        self.desktop.trace_add("write", show_changes)
        show_changes()

        bottom = tk.Frame(self.body, bg=BG)
        bottom.pack(fill="x", pady=(px(8), 0))
        self.pill(bottom, t("Install"), self.start).pack()
        self.label(bottom, t("Not code-signed: if Windows warns, choose More info, then Run anyway."), fg=FAINT,
                   size=8).pack(pady=(px(8), 0))
        self.fit()

    @staticmethod
    def size_text(mb: int) -> str:
        return t("{n} GB", n="%.0f" % (mb / 1000)) if mb >= 1000 else t("{n} MB", n=mb)

    def choose_folder(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(initialdir=os.path.dirname(self.install_dir.get()),
                                         title=t("Install folder"))
        if folder:
            folder = os.path.normpath(folder)
            if os.path.basename(folder).lower() != APP_NAME.lower():
                folder = os.path.join(folder, APP_NAME)
            self.install_dir.set(folder)

    # -- installing

    def start(self, retry=None):
        """The progress view: every step, its dot and state, the step running named, its elapsed time from 10 s,
        a one-tone bar over the real steps, Cancel, and the log (folded)."""
        import time
        tk, px = self.tk, self.px
        self.retrying = retry is not None
        self.todo = list(retry) if self.retrying else missing(self.found)
        self.steps = [(dep.key, t("Install {name}", name=dep.name)) for dep in self.todo] if self.retrying \
            else plan(self.found, self.desktop.get())
        self.clear_body()
        box = self.panel(self.body, t("Installing"))
        self.rows = {}
        for key, text in self.steps:
            line = tk.Frame(box, bg=PANEL)
            line.pack(fill="x", pady=px(4))
            d = self.dot(line, FAINT)
            d.pack(side="left", padx=(0, px(12)))
            self.label(line, text, size=10).pack(side="left")
            state = self.status(line, t("Waiting"))
            state.pack(side="right")
            self.rows[key] = (d, state)
        style = self.ttk.Style(self.root)
        style.theme_use("clam")
        # One tone: the accent on the surface step, no bevel.
        style.configure("Mandy.Horizontal.TProgressbar", troughcolor=PANEL2, background=VIOLET, bordercolor=PANEL2,
                        lightcolor=VIOLET, darkcolor=VIOLET, thickness=px(8))
        self.bar = self.ttk.Progressbar(box, style="Mandy.Horizontal.TProgressbar", maximum=len(self.steps))
        self.bar.pack(fill="x", pady=(px(16), 0))
        self.now = self.label(box, "", fg=TEXT, size=9)
        self.now.pack(anchor="w", pady=(px(8), 0))
        self.hint = self.label(box, "", fg=MUTED, size=8, wraplength=px(520))
        self.hint.pack(anchor="w")
        foot = tk.Frame(self.body, bg=BG)
        foot.pack(fill="x")
        self.log_shown = tk.BooleanVar(value=False)
        self.log_toggle = self.label(foot, "▸ " + t("Show details"), fg=MUTED, size=9, cursor="hand2")
        self.log_toggle.pack(side="left")
        self.log_toggle.bind("<Button-1>", lambda _e: self.toggle_log())
        self.cancel = threading.Event()
        self.cancel_button = self.secondary(foot, t("Cancel"), self.ask_cancel)
        self.cancel_button.pack(side="right")
        self.log = tk.Text(self.body, height=8, bg="#110f1a", fg=MUTED, relief="flat", font=("Consolas", 8),
                           highlightthickness=1, highlightbackground=LINE, wrap="none")
        self.running, self.started = "", time.monotonic()
        self.fit()
        threading.Thread(target=self.work, daemon=True).start()
        self.root.after(50, self.pump)
        self.root.after(1000, self.tick)

    def ask_cancel(self):
        """Stop after the step running now; what is done stays."""
        if not self.cancel.is_set():
            self.cancel.set()
            self.cancel_button.configure(text=t("Stopping after this step…"), cursor="")
            self.cancel_button.unbind("<Button-1>")

    def toggle_log(self):
        if self.log_shown.get():
            self.log.pack_forget()
            self.log_toggle.configure(text="▸ " + t("Show details"))
        else:
            self.log.pack(fill="both", expand=True, pady=(self.px(4), 0))
            self.log_toggle.configure(text="▾ " + t("Hide details"))
        self.log_shown.set(not self.log_shown.get())
        self.fit()

    def post(self, kind, key="", text=""):
        self.events.put((kind, key, text))

    def work(self):
        """The install, off the window's thread; it talks to the window through `events`."""
        import time
        target = self.install_dir.get()
        if self.preview:
            self.preview_work(time)
            return
        if not self.retrying:
            try:
                self.post("start", "copy")
                size = extract_app(os.path.join(BUNDLE, APP_ZIP), target)
                write_icon(target)
                if FROZEN:
                    shutil.copy2(sys.executable, os.path.join(target, SETUP_EXE))
                self.post("done", "copy")
                self.post("start", "shortcuts")
                exe, icon = os.path.join(target, "Mandy.exe"), os.path.join(target, "mandy.ico")
                links = shortcut_paths(self.desktop.get(), shell_folder(CSIDL_PROGRAMS), deps.desktop_dir())
                kept = [link for link in links if place_shortcut(link, exe, icon) == "kept"]
                self.post("done", "shortcuts", t("a shortcut named Mandy that starts something else was left as "
                                                 "it is") if kept else "")
                self.post("start", "register")
                write_registry(registry_values(target, version(), size))
                self.post("done", "register")
            except (OSError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as e:
                self.post("fatal", "", t("Mandy could not be installed: {error}. Close Mandy if it is open, then "
                                         "try again.", error=e))
                return
        probes = {deps.GIT: deps.find_git, deps.RUST: deps.find_cargo, deps.BUILD_TOOLS: deps.msvc_present}
        self.results = install_dependencies(self.todo, self.winget, run_streaming, self.post,
                                            should_stop=self.cancel.is_set,
                                            recheck=lambda key: bool(probes[key]()))
        self.post("finished")

    def preview_work(self, time):
        """--preview: the same events with nothing done. --preview-fail makes Rust fail (the partial end)."""
        for key, _text in self.steps:
            if key in [dep.key for dep in self.todo] and self.cancel.is_set():
                self.post("skipped", key)
                continue
            self.post("start", key)
            direct = PREVIEW_NO_WINGET and key in [dep.key for dep in self.todo]
            for i in range(PREVIEW_STEP_TICKS.get(key, 3)):
                if direct:
                    self.post("phase", key, ("download", "verify", "install")[min(i, 2)])
                time.sleep(0.4)
                self.post("log", key, "preview: %s %d" % (key, i + 1))
            if key == deps.RUST and PREVIEW_SIG_FAIL and not self.retrying:
                self.post("failed", key, direct_failure_cause("signature")[0])
            elif key == deps.RUST and PREVIEW_FAIL and not self.retrying:
                self.post("failed", key, failure_cause(1, "download failed: 0x80072efd")[0])
            else:
                self.post("done", key)
        self.results = {dep.key: {"state": "done", "cause": "", "retry": False} for dep in self.todo}
        if PREVIEW_SIG_FAIL and not self.retrying and deps.RUST in self.results:
            cause, retry = direct_failure_cause("signature")
            self.results[deps.RUST] = {"state": "failed", "cause": cause, "retry": retry}
        elif PREVIEW_FAIL and not self.retrying and deps.RUST in self.results:
            cause, retry = failure_cause(1, "download failed: 0x80072efd")
            self.results[deps.RUST] = {"state": "failed", "cause": cause, "retry": retry}
        self.post("finished")

    def pump(self):
        try:
            while True:
                kind, key, text = self.events.get_nowait()
                self.handle(kind, key, text)
                if kind in ("finished", "fatal"):
                    return
        except queue.Empty:
            pass
        self.root.after(50, self.pump)

    def tick(self):
        """Once a second: the elapsed time of the step running (from 10 s on)."""
        import time
        if not getattr(self, "running", ""):
            return
        row = self.rows.get(self.running)
        if row:
            row[1].configure(text=elapsed_text(time.monotonic() - self.started) or t("Working"))
        self.root.after(1000, self.tick)

    def handle(self, kind, key, text):
        import time
        row = self.rows.get(key)
        if kind == "start" and row:
            self.running, self.started = key, time.monotonic()
            row[0].itemconfigure(row[0].item, fill=VIOLET)
            row[1].configure(text=t("Working"))
            self.now.configure(text=step_text(key))
            self.hint.configure(text=t("The C++ Build Tools are large: this step can take several minutes.")
                                if key == deps.BUILD_TOOLS else "")
            self.fit()
        elif kind == "phase" and row:
            self.now.configure(text=phase_text(key, text))
            self.fit()
        elif kind == "log":
            self.log.insert("end", text + "\n")
            self.log.see("end")
        elif kind == "done" and row:
            row[0].itemconfigure(row[0].item, fill=OK)
            row[1].configure(text=t("Done") + (" (" + text + ")" if text else ""))
            self.advance()
        elif kind == "failed" and row:
            row[0].itemconfigure(row[0].item, fill=DANGER)
            row[1].configure(text=t("Not installed"))
            self.advance()
        elif kind == "skipped" and row:
            row[1].configure(text=t("Not started"))
        elif kind == "fatal":
            self.running = ""
            self.now.configure(text=text, fg=DANGER, wraplength=self.px(520))
            self.cancel_button.pack_forget()
            self.secondary(self.body, t("Close"), self.root.destroy).pack(anchor="w", pady=(self.px(12), 0))
            self.fit()
        elif kind == "finished":
            self.running = ""
            self.finish()

    def advance(self):
        """One step more on the bar (ttk's step() wraps back to 0 at the maximum)."""
        self.bar["value"] = min(float(self.bar["maximum"]), float(self.bar["value"]) + 1)

    def finish(self):
        """All in: Mandy is installed, LAUNCH MANDY. Some out: how many are in, each one that is not and why,
        RETRY those only (never on its own), Launch Mandy as the second choice."""
        tk, px = self.tk, self.px
        self.clear_body()
        try:   # the end screen's buttons answer the first click: the window has the focus (it may have lost it)
            self.root.lift()
            self.root.focus_force()
        except tk.TclError:
            pass
        self.previous = {**getattr(self, "previous", {}), **self.results}
        done = summary(self.previous)
        if not done["failed"]:
            box = self.panel(self.body, t("Mandy is installed."))
            self.label(box, t("Everything Mandy needs is on this PC."), fg=MUTED, size=9).pack(anchor="w")
            end = tk.Frame(self.body, bg=BG)
            end.pack(fill="x")
            self.pill(end, t("Launch Mandy"), self.launch).pack(side="left")
            self.secondary(end, t("Close"), self.root.destroy).pack(side="left", padx=(px(16), 0))
            self.fit()
            return
        box = self.panel(self.body, t("{ok} of {total} installed", ok=done["ok"], total=done["total"]))
        self.label(box, t("Mandy is installed and nothing is lost. Not installed:"), fg=MUTED, size=9
                   ).pack(anchor="w", pady=(0, px(8)))
        for dep, info in done["failed"]:
            line = tk.Frame(box, bg=PANEL)
            line.pack(fill="x", pady=px(4))
            self.dot(line, DANGER if info["state"] == "failed" else FAINT).pack(side="left", padx=(0, px(12)),
                                                                                  anchor="n", pady=px(8))
            names = tk.Frame(line, bg=PANEL)
            names.pack(side="left", fill="x", expand=True)
            self.label(names, dep.name, size=10).pack(anchor="w")
            why = info["cause"] + " " + (t("Trying again can help.") if info["retry"]
                                         else t("Trying again will not help."))
            self.label(names, why, fg=MUTED, size=8, wraplength=px(480)).pack(anchor="w")
        again = retry_plan(self.previous)
        end = tk.Frame(self.body, bg=BG)
        end.pack(fill="x")
        self.pill(end, retry_label(again), lambda: self.start(retry=again)).pack(side="left")
        self.secondary(end, t("Launch Mandy"), self.launch).pack(side="left", padx=(px(16), 0))
        self.label(self.body, t("{tools} are required: Mandy needs them to build and update. The launcher asks "
                                "for them again at start.",
                                tools=", ".join(dep.name for dep in again)), fg=FAINT, size=8
                   ).pack(anchor="w", pady=(px(8), 0))
        self.fit()

    def launch(self):
        exe = os.path.join(self.install_dir.get(), "Mandy.exe")
        if not self.preview and os.path.exists(exe):
            try:
                deps.refresh_path()   # Mandy starts with the PATH the tools just installed added
            except OSError:
                pass
            subprocess.Popen([exe], cwd=os.path.dirname(exe), close_fds=True)
        self.root.destroy()


class UninstallWindow(Window):
    """Uninstall in the same look: what goes, the box for the launcher's own folder (unticked), Uninstall/Cancel,
    then the result and Close."""

    def __init__(self, install_dir: str, preview: bool = False):
        super().__init__(t("Uninstall Mandy"), preview)
        self.install_dir = install_dir
        self.delete_data = self.tk.BooleanVar(value=False)
        candidates = shortcut_candidates()
        exe = os.path.join(install_dir, "Mandy.exe")
        # The shortcuts that start our Mandy.exe, read now: the list shows exactly what goes.
        self.shortcuts = [c for c in candidates if os.path.lexists(c)] if preview else our_shortcuts(candidates, exe)
        self.header(t("Uninstall Mandy"), t("Removes Mandy from this PC."))
        self.show_choices()

    def show_choices(self):
        tk, px = self.tk, self.px
        self.clear_body()
        what = self.panel(self.body, t("What is removed"))
        for item in uninstall_items(self.install_dir, self.shortcuts):
            line = tk.Frame(what, bg=PANEL)
            line.pack(fill="x", pady=px(4))
            self.dot(line, FAINT).pack(side="left", padx=(0, px(12)))
            self.label(line, item, fg=MUTED, size=9).pack(side="left")
        mine = self.panel(self.body, t("Your Mandy folder"))
        self.check(mine, t("Also delete my Mandy folder (repo, settings)"), self.delete_data).pack(anchor="w")
        self.label(mine, user_data_dir(), fg=FAINT, size=8).pack(anchor="w", padx=(px(24), 0), pady=(px(4), 0))
        self.label(self.body, t("Your game is never touched."), fg=MUTED, size=9).pack(anchor="w", pady=(0, px(16)))
        buttons = tk.Frame(self.body, bg=BG)
        buttons.pack(fill="x")
        self.pill(buttons, t("Uninstall"), self.start).pack(side="left")
        self.secondary(buttons, t("Cancel"), self.root.destroy).pack(side="left", padx=(px(16), 0))
        self.fit()

    def start(self):
        self.clear_body()
        box = self.panel(self.body, t("Uninstalling"))
        self.state = self.label(box, t("Working"), fg=TEXT, size=10)
        self.state.pack(anchor="w")
        self.fit()
        threading.Thread(target=self.work, args=(self.delete_data.get(),), daemon=True).start()
        self.root.after(50, self.pump)

    def work(self, delete_data: bool):
        if self.preview:
            import time
            time.sleep(1.0)
            self.events.put(([], []))
            return
        try:
            result = uninstall(self.install_dir, shortcut_candidates(), delete_data)
        except OSError as e:
            result = ([], [str(e)])
        delete_registry()
        self.events.put(result)

    def pump(self):
        try:
            _shortcuts, left = self.events.get_nowait()
        except queue.Empty:
            self.root.after(50, self.pump)
            return
        px = self.px
        if left:
            self.state.configure(text=t("Mandy is removed, but these could not be deleted:\n{paths}",
                                        paths="\n".join(left)), fg=WARN, wraplength=px(520))
        else:
            self.state.configure(text=t("Mandy is removed."), fg=OK)
        self.pill(self.body, t("Close"), self.root.destroy).pack(anchor="w")
        self.fit()


if __name__ == "__main__":
    try:  # a redirected stdout is strict ANSI code page under -I; write '?' for what it cannot encode
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    sys.exit(main())

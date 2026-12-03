"""What Mandy needs on a Windows PC besides itself, how to tell it is there, and how winget installs it.

Shared by the launcher (tools/leonida_launcher.py: the Play page's "Missing: ... [Install]" banner and PLAY's own
check) and by Mandy Setup (tools/mandy_setup.py), so both look in the same places and install the same packages:

- Git: on PATH, else where Git for Windows installs it (Program Files, or %LOCALAPPDATA%\\Programs for one user).
  Update Mandy needs it; PLAY does not.
- Rust: cargo on PATH, in %CARGO_HOME%\\bin, or in rustup's default %USERPROFILE%\\.cargo\\bin (where
  d3d12/scripts/build-nvidia.ps1 finds it too).
- The C++ Build Tools: an instance vswhere lists with the VC tools, previews included (the build's own preflight).
  The only one that asks Windows for administrator rights.

Standard library only; every probe takes its lookups as arguments, so the tests replace them.

    python -I tools/mandy_deps.py        prints what is missing, one name a line (exit 1 when something is)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

WINDOWS = os.name == "nt"

GIT, RUST, BUILD_TOOLS = "git", "rust", "build_tools"
ORDER = (GIT, RUST, BUILD_TOOLS)
# What each is called where a player reads it.
LABELS = {GIT: "Git", RUST: "Rust", BUILD_TOOLS: "C++ Build Tools"}
WINGET_IDS = {GIT: "Git.Git", RUST: "Rustlang.Rustup", BUILD_TOOLS: "Microsoft.VisualStudio.2022.BuildTools"}
# The Visual Studio installer's own options: its progress shown, nothing asked, the C++ workload.
BUILD_TOOLS_OVERRIDE = "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
NEEDS_ADMIN = {BUILD_TOOLS}
MSVC_COMPONENT = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
WINGET_COMMON = ["-e", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements"]


def find_git(windows: bool = WINDOWS, which=shutil.which, isfile=os.path.isfile, env=None) -> str | None:
    """git's program: the one on PATH, else (Windows) where Git for Windows installs it, for the machine or for this
    user. A program started before Git was installed still has the PATH it started with."""
    found = which("git")
    if found:
        return found
    if not windows:
        return None
    env = os.environ if env is None else env
    for base in (env.get("ProgramFiles"), env.get("ProgramW6432"), env.get("ProgramFiles(x86)"),
                 os.path.join(env["LOCALAPPDATA"], "Programs") if env.get("LOCALAPPDATA") else None):
        if base:
            path = os.path.join(base, "Git", "cmd", "git.exe")
            if isfile(path):
                return path
    return None


def find_cargo(which=shutil.which, isfile=os.path.isfile, env=None, windows: bool = WINDOWS) -> str | None:
    """cargo where build-nvidia.ps1 finds it: on PATH, in %CARGO_HOME%\\bin, or in rustup's default
    %USERPROFILE%\\.cargo\\bin (where it is right after an install that a running program's PATH does not show)."""
    found = which("cargo")
    if found:
        return found
    env = os.environ if env is None else env
    name = "cargo.exe" if windows else "cargo"
    places = [os.path.join(env["CARGO_HOME"], "bin")] if env.get("CARGO_HOME") else []
    places.append(os.path.join(env.get("USERPROFILE") or os.path.expanduser("~"), ".cargo", "bin"))
    return next((os.path.join(p, name) for p in places if isfile(os.path.join(p, name))), None)


def vswhere_path(env=None) -> str:
    env = os.environ if env is None else env
    base = env.get("ProgramFiles(x86)") or env.get("ProgramFiles") or ""
    return os.path.join(base, "Microsoft Visual Studio", "Installer", "vswhere.exe") if base else ""


def msvc_present(run=None, isfile=os.path.isfile, env=None) -> bool:
    """Visual Studio's C++ build tools: an instance `vswhere -products * -prerelease -requires <VC tools>` lists."""
    vswhere = vswhere_path(env)
    if not vswhere or not isfile(vswhere):
        return False
    command = [vswhere, "-products", "*", "-prerelease", "-requires", MSVC_COMPONENT, "-property", "installationPath"]
    try:
        done = (run or (lambda c: subprocess.run(c, capture_output=True, text=True, timeout=30, check=False,
                                                 stdin=subprocess.DEVNULL)))(command)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and bool(done.stdout.strip())


def find_winget(which=shutil.which, isfile=os.path.isfile, env=None) -> str | None:
    found = which("winget")
    if found:
        return found
    env = os.environ if env is None else env
    if not env.get("LOCALAPPDATA"):
        return None
    path = os.path.join(env["LOCALAPPDATA"], "Microsoft", "WindowsApps", "winget.exe")
    return path if isfile(path) else None


def missing(git=None, cargo=None, msvc=None) -> list[str]:
    """What is not here, in ORDER (GIT, RUST, BUILD_TOOLS). The probes default to the real ones."""
    found = {GIT: (git or find_git)(), RUST: (cargo or find_cargo)(), BUILD_TOOLS: (msvc or msvc_present)()}
    return [name for name in ORDER if not found[name]]


def winget_args(name: str) -> list[str]:
    """winget's arguments that install `name` (after the program itself)."""
    args = ["install", "--id", WINGET_IDS[name], *WINGET_COMMON]
    if name == BUILD_TOOLS:
        args += ["--override", BUILD_TOOLS_OVERRIDE]
    return args


def install_plan(names, winget: str) -> list[list[str]]:
    """The winget commands that install `names`, in ORDER (Git first, the Build Tools, which ask for administrator
    rights, last)."""
    return [[winget, *winget_args(name)] for name in ORDER if name in names]


def labels(names) -> list[str]:
    return [LABELS[name] for name in ORDER if name in names]


def _registry_path(read=None) -> list[str]:
    """The machine's PATH then the user's, as Windows keeps them (the registry), %VARIABLES% expanded."""
    if read is None:
        def read(hive_name, key, value):
            import winreg
            hive = getattr(winreg, hive_name)
            with winreg.OpenKey(hive, key) as k:
                return winreg.QueryValueEx(k, value)[0]
    parts: list[str] = []
    for hive, key in (("HKEY_LOCAL_MACHINE", r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      ("HKEY_CURRENT_USER", "Environment")):
        try:
            value = read(hive, key, "Path")
        except OSError:
            continue
        parts += [os.path.expandvars(p) for p in str(value).split(os.pathsep) if p]
    return parts


def refresh_path(env=None, read=None) -> list[str]:
    """This process's PATH brought up to Windows' (after an install, which changes the registry's, not ours): the
    registry's entries this PATH lacks are added after the ones it has. Returns the entries added."""
    env = os.environ if env is None else env
    current = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    seen = {os.path.normcase(os.path.normpath(p)) for p in current}
    added = []
    for part in _registry_path(read):
        key = os.path.normcase(os.path.normpath(part))
        if key not in seen:
            seen.add(key)
            added.append(part)
    if added:
        env["PATH"] = os.pathsep.join(current + added)
    return added


# ---------------------------------------------------------------- the windows' title bar (the launcher's and Mandy Setup's)

def dark_title_bar(window, windows: bool = WINDOWS, dll=None) -> bool:
    """Windows' dark title bar on a Tk window, once it is mapped (DWMWA_USE_IMMERSIVE_DARK_MODE: 20, 19 before
    Windows 10 20H1). True when Windows took it; `dll` (ctypes.windll) is replaced in the tests."""
    if not windows:
        return False
    try:
        import ctypes
        dll = dll or ctypes.windll
        window.update_idletasks()
        hwnd = dll.user32.GetParent(window.winfo_id())
        on = ctypes.c_int(1)
        for attribute in (20, 19):
            if dll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                return True
    except (OSError, AttributeError):
        pass
    return False


# ---------------------------------------------------------------- shortcuts (the launcher's and Mandy Setup's)

SHORTCUT_NAME = "Mandy.lnk"
SHOW_MINIMIZED = 7   # IShellLink's SW_SHOWMINNOACTIVE: Launcher.bat's console starts minimized, the window shows

# A .lnk with an AppUserModelID (WScript.Shell cannot set one): IShellLinkW, then its IPropertyStore's
# PKEY_AppUserModel_ID {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3},5, then IPersistFile. Its values are the script's
# arguments, never pasted into the code.
_LINK_TYPE = r"""
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;
public static class MandyShortcut {
  [ComImport, Guid("00021401-0000-0000-C000-000000000046")] class CShellLink {}
  [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
  interface IShellLinkW {
    void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder f, int c, IntPtr d, uint fl);
    void GetIDList(out IntPtr p); void SetIDList(IntPtr p);
    void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
    void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c);
    void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string s);
    void GetHotkey(out short h); void SetHotkey(short h);
    void GetShowCmd(out int i); void SetShowCmd(int i);
    void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder s, int c, out int i);
    void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string s, int i);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string s, uint r);
    void Resolve(IntPtr h, uint f);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string s);
  }
  [StructLayout(LayoutKind.Sequential, Pack = 4)] struct PropertyKey { public Guid fmtid; public uint pid; }
  [StructLayout(LayoutKind.Explicit)] struct PropVariant { [FieldOffset(0)] public ushort vt; [FieldOffset(8)] public IntPtr p; }
  [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
  interface IPropertyStore {
    void GetCount(out uint c); void GetAt(uint i, out PropertyKey k); void GetValue(ref PropertyKey k, out PropVariant v);
    void SetValue(ref PropertyKey k, ref PropVariant v); void Commit();
  }
  public static void Make(string lnk, string target, string args, string dir, string icon, string appId, int show) {
    IShellLinkW link = (IShellLinkW)new CShellLink();
    link.SetPath(target); link.SetArguments(args); link.SetWorkingDirectory(dir); link.SetShowCmd(show);
    if (icon.Length > 0) link.SetIconLocation(icon, 0);
    IPropertyStore store = (IPropertyStore)link;
    PropertyKey key = new PropertyKey(); key.fmtid = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"); key.pid = 5;
    PropVariant value = new PropVariant(); value.vt = 31; value.p = Marshal.StringToCoTaskMemUni(appId);
    try { store.SetValue(ref key, ref value); store.Commit(); } finally { Marshal.FreeCoTaskMem(value.p); }
    ((IPersistFile)link).Save(lnk, true);
  }
}
"""
_LINK_SCRIPT = ("param($Lnk, $Target, $LinkArgs, $Dir, $Icon, $AppId, [int]$Show)\n$ErrorActionPreference = 'Stop'\n"
                "Add-Type -TypeDefinition @'\n" + _LINK_TYPE.strip() + "\n'@\n"
                "[MandyShortcut]::Make($Lnk, $Target, $LinkArgs, $Dir, $Icon, $AppId, $Show)\n")


def desktop_dir(env=None) -> str:
    """The user's desktop as Windows has it (a redirected one, OneDrive's, included), else <home>/Desktop."""
    try:
        import ctypes
        buffer = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buffer) == 0 and buffer.value:
            return buffer.value   # CSIDL_DESKTOPDIRECTORY
    except (OSError, AttributeError, ImportError):
        pass
    env = os.environ if env is None else env
    return os.path.join(env.get("USERPROFILE") or os.path.expanduser("~"), "Desktop")


def shortcut_command(lnk: str, target: str, arguments: str, workdir: str, icon: str, app_id: str,
                     show: int = SHOW_MINIMIZED, script: str | None = None) -> list[str]:
    """The PowerShell run that writes `lnk` (its script, `script`, is written to a file by create_shortcut)."""
    return ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script or "",
            "-Lnk", lnk, "-Target", target, "-LinkArgs", arguments, "-Dir", workdir, "-Icon", icon, "-AppId", app_id,
            "-Show", str(show)]


def create_shortcut(lnk: str, target: str, arguments: str, workdir: str, icon: str, app_id: str,
                    show: int = SHOW_MINIMIZED, run=None, temp: str | None = None) -> None:
    """Writes the shortcut `lnk` (never over an existing one: FileExistsError). Raises OSError when it could not."""
    if os.path.lexists(lnk):
        raise FileExistsError(lnk)
    import tempfile
    folder = temp or tempfile.mkdtemp(prefix="mandy-shortcut-")
    script = os.path.join(folder, "make-shortcut.ps1")
    with open(script, "w", encoding="utf-8-sig", newline="\n") as f:   # with a BOM: Windows PowerShell reads UTF-8
        f.write(_LINK_SCRIPT)
    command = shortcut_command(lnk, target, arguments, workdir, icon, app_id, show, script)
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
    try:
        done = (run or (lambda c: subprocess.run(c, capture_output=True, text=True, timeout=120, check=False,
                                                 stdin=subprocess.DEVNULL, **kwargs)))(command)
    finally:
        if temp is None:
            shutil.rmtree(folder, ignore_errors=True)
    if done.returncode != 0:
        raise OSError((done.stderr or done.stdout or "the shortcut could not be written").strip()[-400:])


def png_to_ico(png: bytes, largest: int = 256) -> bytes:
    """An .ico holding `png` (an 8-bit RGBA or RGB PNG, not interlaced) as one PNG image (Windows Vista and later read
    those), first made at most `largest` pixels wide by averaging square blocks. Standard library only."""
    import struct
    import zlib
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    width, height, depth, kind, _c, _f, interlace = struct.unpack(">IIBBBBB", png[16:29])
    channels = {6: 4, 2: 3}.get(kind)
    if depth != 8 or channels is None or interlace:
        raise ValueError("only 8-bit RGB or RGBA PNGs that are not interlaced")
    scale = max(1, -(-max(width, height) // largest))
    if scale > 1:
        data, pos = b"", 8
        while pos < len(png):
            length, name = struct.unpack(">I4s", png[pos:pos + 8])
            if name == b"IDAT":
                data += png[pos + 8:pos + 8 + length]
            pos += 12 + length
        raw = zlib.decompress(data)
        stride = width * channels
        rows, previous, at = [], bytearray(stride), 0
        for _ in range(height):
            kind_filter, line = raw[at], bytearray(raw[at + 1:at + 1 + stride])
            at += 1 + stride
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up = previous[i]
                corner = previous[i - channels] if i >= channels else 0
                if kind_filter == 1:
                    line[i] = (line[i] + left) & 0xFF
                elif kind_filter == 2:
                    line[i] = (line[i] + up) & 0xFF
                elif kind_filter == 3:
                    line[i] = (line[i] + ((left + up) >> 1)) & 0xFF
                elif kind_filter == 4:
                    p = left + up - corner
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                    line[i] = (line[i] + (left if pa <= pb and pa <= pc else up if pb <= pc else corner)) & 0xFF
            rows.append(line)
            previous = line
        new_w, new_h = width // scale, height // scale
        out = bytearray()
        for y in range(new_h):
            out.append(0)
            for x in range(new_w):
                for c in range(channels):
                    total = sum(rows[y * scale + dy][(x * scale + dx) * channels + c]
                                for dy in range(scale) for dx in range(scale))
                    out.append(total // (scale * scale))

        def chunk(name, body):
            return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body) & 0xFFFFFFFF)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", new_w, new_h, 8, kind, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(out), 9)) + chunk(b"IEND", b""))
        width, height = new_w, new_h
    entry = struct.pack("<BBBBHHII", width % 256, height % 256, 0, 0, 1, 32, len(png), 6 + 16)
    return struct.pack("<HHH", 0, 1, 1) + entry + png


def main(argv: list[str]) -> int:
    gone = missing()
    for name in gone:
        print(LABELS[name])
    return 1 if gone else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

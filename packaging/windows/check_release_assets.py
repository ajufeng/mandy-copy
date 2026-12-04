"""Check every file a release would ship before it is attached to the draft release.

    python -I packaging/windows/check_release_assets.py PATH...   # files or folders (walked)

Each file goes through scripts/check_no_game_data.py's detector. That detector also flags any Windows executable
("PE executable"), and a release is made of executables: leonida.exe built in the same job, the frozen launcher and
its Python runtime, and the installer. So a PE match is accepted only for the names this pipeline builds (.exe, .dll,
.pyd); any other format it recognises fails the check. Any file whose name is one of the third-party SDK libraries
the scripts fetch separately (DLSS, Streamline, FidelityFX, the Agility SDK) fails too: those are never shipped.

Exit 0 when everything passes, 1 when something matched, 2 on a missing or unreadable input.
"""
from __future__ import annotations

import fnmatch
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# Executables and libraries this pipeline builds or freezes; a PE match on them is expected.
PE_SUFFIXES = (".exe", ".dll", ".pyd")
# The NVIDIA, AMD and Microsoft SDK libraries the start scripts fetch on the player's machine; never in a release.
SDK_NAMES = (
    "nvngx*.dll",
    "nvsdk_ngx*",
    "sl.*.dll",
    "sl_*.dll",
    "nvapi*.dll",
    "amd_fidelityfx*",
    "ffx_*.dll",
    "fidelityfx*",
    "d3d12core.dll",
    "d3d12sdklayers.dll",
)


def load_detector():
    path = os.path.join(REPO, "scripts", "check_no_game_data.py")
    spec = importlib.util.spec_from_file_location("check_no_game_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def files_under(paths):
    for path in paths:
        if os.path.isdir(path):
            for folder, _, names in os.walk(path):
                for name in sorted(names):
                    yield os.path.join(folder, name)
        else:
            yield path


def problems(paths, detector=None):
    """[(path, reason)] for every file that must not be shipped; raises OSError for a missing input."""
    detector = detector or load_detector()
    found = []
    for path in files_under(paths):
        name = os.path.basename(path).lower()
        if any(fnmatch.fnmatch(name, pattern) for pattern in SDK_NAMES):
            found.append((path, "third-party SDK library (fetched on the player's machine, never shipped)"))
            continue
        kind = detector.classify_file(path)
        if not kind:
            continue
        if kind == "PE executable" and name.endswith(PE_SUFFIXES):
            continue
        found.append((path, kind))
    return found


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    for path in argv:
        if not os.path.exists(path):
            print(f"missing: {path}", file=sys.stderr)
            return 2
    try:
        found = problems(argv)
    except OSError as e:
        print(f"unreadable: {e}", file=sys.stderr)
        return 2
    for path, reason in found:
        print(f"{path}: {reason}")
    if found:
        print(f"{len(found)} file(s) must not be shipped.", file=sys.stderr)
        return 1
    print("release assets: nothing that must not be shipped")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

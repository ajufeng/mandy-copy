"""Leonida's save folders: list, back up, restore, import saves from elsewhere, duplicate, delete, import and export
blobs, look at bytes.

The layout is the D3D12 runtime's (d3d12/crates/leonida-hle/src/modules/xgamesave.rs):

    <data>/data/7952987A/saves/<user id>/<configuration>/<Name>~<FNV-1a 64 hex>/v<N>/{0, 1, ..., manifest}

`<Name>` is the container name with every byte but letters, digits, `-` and `_` written `%XX` and cut to 100
characters, the hash is the 64-bit FNV-1a of the exact name. The highest `v<N>` with a readable manifest is the
container. `manifest` is length-prefixed strings (u32 LE): container name, display name, then the blob names; blob
`i` is the file `i`. The runtime removes older versions when it next opens the container.

Standard library only and no Tkinter: the launcher's Saves page (tools/leonida_launcher.py) is a window over this,
and tests/test_leonida_saves.py runs it on fake trees. Nothing here decrypts or decompresses anything: a blob whose
bytes look random is reported as packed or encrypted and left alone (docs/saves.md, docs/launcher.md).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import struct
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field

TITLE_DIR = "7952987A"
READABLE = 100
MANIFEST = "manifest"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


class SaveError(Exception):
    """A user-facing failure."""


# ---------------------------------------------------------------- names

def fnv1a64(name: str) -> int:
    h = FNV_OFFSET
    for b in name.encode("utf-8"):
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def file_name(name: str) -> str:
    out = []
    for b in name.encode("utf-8"):
        c = chr(b)
        out.append(c if (c.isascii() and (c.isalnum() or c in "-_")) else f"%{b:02X}")
    return "".join(out)


def container_dir_name(name: str) -> str:
    """The folder name of container `name`, as the runtime makes it."""
    return f"{file_name(name)[:READABLE]}~{fnv1a64(name):016x}"


def valid_container_name(name: str) -> bool:
    """The runtime's rule (XGameSave's documented container names)."""
    path, _, file = name.rpartition("/")
    if len(name) > 256 or not file or file.endswith(".") or ".." in file:
        return False
    return (all(c.isascii() and (c.isalnum() or c in "_/") for c in path)
            and all(c.isascii() and (c.isalnum() or c in "_.-") for c in file))


def build_manifest(name: str, display: str, blobs: list[str]) -> bytes:
    out = bytearray()
    for text in [name, display, *blobs]:
        raw = text.encode("utf-8")
        out += struct.pack("<I", len(raw)) + raw
    return bytes(out)


def parse_manifest(data: bytes) -> list[str] | None:
    out, pos = [], 0
    while pos < len(data):
        if pos + 4 > len(data):
            return None
        (length,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if pos + length > len(data):
            return None
        try:
            out.append(data[pos:pos + length].decode("utf-8"))
        except UnicodeDecodeError:
            return None
        pos += length
    return out if len(out) >= 2 else None


def version_number(name: str) -> int | None:
    m = re.fullmatch(r"v([1-9][0-9]*)", name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- scanning

@dataclass
class Blob:
    name: str
    index: int
    path: str
    size: int
    modified: float


@dataclass
class Container:
    user: str
    config: str
    folder: str          # <Name>~<hash>
    path: str
    name: str = ""
    display: str = ""
    version: int = 0     # newest readable version
    highest: int = 0     # highest v<N> of any kind
    blobs: list[Blob] = field(default_factory=list)
    problem: str = ""

    @property
    def modified(self) -> float:
        return max((b.modified for b in self.blobs), default=0.0)

    @property
    def size(self) -> int:
        return sum(b.size for b in self.blobs)


def saves_root(data_dir: str) -> str:
    """<data>/data/7952987A/saves, the folder the runtime keeps saves in (LEONIDA_DATA_DIR is <data>/data)."""
    return os.path.join(data_dir, "data", TITLE_DIR, "saves")


def backups_dir(data_dir: str) -> str:
    return os.path.join(data_dir, "save-backups")


def read_container(user: str, config: str, path: str) -> Container:
    folder = os.path.basename(path)
    container = Container(user, config, folder, path)
    numbers = []
    for entry in os.listdir(path):
        n = version_number(entry)
        if n is not None and os.path.isdir(os.path.join(path, entry)):
            numbers.append(n)
    container.highest = max(numbers, default=0)
    for n in sorted(numbers, reverse=True):
        vdir = os.path.join(path, f"v{n}")
        try:
            with open(os.path.join(vdir, MANIFEST), "rb") as f:
                names = parse_manifest(f.read())
        except OSError:
            names = None
        if names is None:
            continue
        container.version, container.name, container.display = n, names[0], names[1]
        for index, blob in enumerate(names[2:]):
            bpath = os.path.join(vdir, str(index))
            try:
                st = os.stat(bpath)
                container.blobs.append(Blob(blob, index, bpath, st.st_size, st.st_mtime))
            except OSError:
                container.blobs.append(Blob(blob, index, bpath, 0, 0.0))
        return container
    container.problem = "no version has a readable manifest" if numbers else "no version folder"
    return container


def scan(root: str) -> list[Container]:
    """Every container under `root` (the saves folder): user / configuration / container folders."""
    found = []
    if not os.path.isdir(root):
        return found
    for user in sorted(os.listdir(root)):
        upath = os.path.join(root, user)
        if not os.path.isdir(upath):
            continue
        for config in sorted(os.listdir(upath)):
            cpath = os.path.join(upath, config)
            if not os.path.isdir(cpath):
                continue
            for folder in sorted(os.listdir(cpath)):
                path = os.path.join(cpath, folder)
                if os.path.isdir(path) and "~" in folder and not folder.endswith((".gone", ".new")):
                    found.append(read_container(user, config, path))
    return found


# ---------------------------------------------------------------- backups

def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def unique_path(folder: str, base: str, ext: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path, n = os.path.join(folder, base + ext), 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(folder, f"{base}-{n}{ext}")
    return path


def backup(root: str, backup_folder: str, containers: list[Container] | None = None, label: str = "") -> str:
    """A ZIP of the given containers (all when None) in `backup_folder`, paths relative to `root`."""
    chosen = scan(root) if containers is None else containers
    if not chosen:
        raise SaveError("There are no saves to back up.")
    path = unique_path(backup_folder, stamp() + (f"-{label}" if label else ""), ".zip")
    tmp = path + ".part"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for c in chosen:
                for base, _dirs, files in os.walk(c.path):
                    for name in files:
                        full = os.path.join(base, name)
                        z.write(full, os.path.relpath(full, root).replace(os.sep, "/"))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def list_backups(backup_folder: str) -> list[str]:
    if not os.path.isdir(backup_folder):
        return []
    return sorted((os.path.join(backup_folder, n) for n in os.listdir(backup_folder) if n.endswith(".zip")),
                  reverse=True)


def unsafe_part(part: str) -> bool:
    """A ZIP entry's path part that could leave the folder it is extracted to (or name a drive or a stream)."""
    return part in ("", ".", "..") or ":" in part or "\\" in part


def zip_containers(zip_path: str) -> set[str]:
    """The `<user>/<config>/<container folder>` prefixes inside a backup; SaveError when it is not a backup."""
    prefixes = set()
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                parts = name.split("/")
                if len(parts) < 5 or any(unsafe_part(p) for p in parts):
                    raise SaveError(f"Not a save backup: unexpected entry {name!r}.")
                prefixes.add("/".join(parts[:3]))
    except zipfile.BadZipFile as exc:
        raise SaveError(f"Not a ZIP file: {exc}") from exc
    if not prefixes:
        raise SaveError("The backup is empty.")
    return prefixes


def restore(root: str, backup_folder: str, zip_path: str) -> str:
    """Puts the containers of a backup back, replacing the same ones. Backs up the current saves first (when
    there are any); returns that backup's path ('' if none was needed)."""
    prefixes = zip_containers(zip_path)
    before = ""
    if scan(root):
        before = backup(root, backup_folder, label="before-restore")
    staging = os.path.join(os.path.dirname(root), "restore.new")
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(staging)
        for prefix in sorted(prefixes):
            target = os.path.join(root, *prefix.split("/"))
            if os.path.isdir(target):
                shutil.rmtree(target)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(os.path.join(staging, *prefix.split("/")), target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return before


# ---------------------------------------------------------------- importing saves from elsewhere

# xuser::XUID (d3d12/crates/leonida-hle/src/modules/xuser.rs) as Provider::open names its folder ({:016X}): a
# constant, so every player's saves are in the same user folder.
XUID_DIR = "0009000000000001"
HEX16 = re.compile(r"[0-9A-Fa-f]{16}")
CONTAINER_DIR = re.compile(r".+~[0-9A-Fa-f]{16}")
IMPORT_DEPTH = 8          # folder levels looked into below the chosen folder
IMPORT_FOLDERS = 20000    # folders looked at before giving up (a whole drive chosen by mistake)


class NeedsConfiguration(SaveError):
    """The source does not say which configuration folder its saves belong to, and this PC has none or several.
    The runtime names that folder after the id the title passes (Provider::open), so there is no constant to use."""

    def __init__(self, message: str, several: bool = False):
        super().__init__(message)
        self.several = several


@dataclass
class ImportItem:
    container: Container  # read where it was found (the source folder, or the ZIP extracted to staging)
    config: str           # the configuration folder it goes to
    from_source: bool     # that folder came from the source's own path (else: this PC's only one)
    target: str           # <root>/<XUID>/<config>/<container folder>
    replaces: bool        # a container with that folder is already there


@dataclass
class ImportPlan:
    source: str
    items: list[ImportItem]
    skipped: list[tuple[str, str]]  # (path inside the source, why)
    staging: str = ""               # the extracted ZIP, removed by apply_import or discard_import


def _config_of(parts: list[str]) -> str:
    """The configuration a container's path names, `.../<16 hex user>/<config>/<container>`, else ''."""
    if len(parts) >= 3 and HEX16.fullmatch(parts[-3]) and not unsafe_part(parts[-2]):
        return parts[-2]
    return ""


def _extract_zip(zip_path: str, folder: str) -> None:
    """Every entry of the ZIP into `folder` (modified times kept); SaveError, extracting nothing, when an entry
    would leave it (the checks of zip_containers)."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            infos = z.infolist()
            for info in infos:
                name = info.filename[:-1] if info.is_dir() else info.filename
                if any(unsafe_part(p) for p in name.split("/")):
                    raise SaveError(f"Unsafe entry in the ZIP: {info.filename!r}. Nothing was imported.")
            for info in infos:
                out = z.extract(info, folder)
                if not info.is_dir():
                    when = time.mktime(info.date_time + (0, 0, -1))
                    os.utime(out, (when, when))
    except zipfile.BadZipFile as exc:
        raise SaveError(f"Not a ZIP file: {exc}") from exc


def _start_of_saves(folder: str) -> str:
    """The saves folder inside a whole data folder or a 7952987A folder; `folder` itself otherwise."""
    for inner in (("data", TITLE_DIR, "saves"), (TITLE_DIR, "saves")):
        path = os.path.join(folder, *inner)
        if os.path.isdir(path):
            return path
    return folder


def _is_link(path: str) -> bool:
    return os.path.islink(path) or getattr(os.path, "isjunction", lambda _p: False)(path)


def find_containers(folder: str, lead: list[str] | None = None
                    ) -> tuple[list[tuple[Container, str]], list[tuple[str, str]]]:
    """Every container (a folder `<Name>~<16 hex>` with a version holding a readable manifest) at or under
    `folder`, at any level: ([(container, the configuration its path names or '')], [(path, why skipped)]).
    `lead` is the path down to `folder` that counts for the configuration: a folder's own absolute path; nothing
    for an extracted ZIP, where only the path inside the ZIP counts. Other folders and files are ignored."""
    start = os.path.abspath(folder)
    found: list[tuple[Container, str]] = []
    skipped: list[tuple[str, str]] = []

    def take(path: str, parts: list[str]) -> None:
        c = read_container("", "", path)
        if c.version:
            found.append((c, _config_of(parts)))
        else:
            skipped.append((os.path.relpath(path, os.path.dirname(start)).replace(os.sep, "/"), c.problem))

    lead = list(lead or [])
    if CONTAINER_DIR.fullmatch(os.path.basename(start)):
        take(start, lead or [os.path.basename(start)])
        return found, skipped
    stack, seen = [(start, lead, 0)], 0
    while stack:
        base, parts, depth = stack.pop()
        try:
            names = sorted(os.listdir(base))
        except OSError:
            continue
        for name in names:
            path = os.path.join(base, name)
            if not os.path.isdir(path) or _is_link(path):
                continue
            seen += 1
            if seen > IMPORT_FOLDERS:
                raise SaveError("This folder holds too many folders to look through. Choose the saves folder, the "
                                "old data folder or a ZIP instead.")
            if CONTAINER_DIR.fullmatch(name):
                take(path, parts + [name])
            elif depth + 1 < IMPORT_DEPTH and not name.endswith((".new", ".gone")):
                stack.append((path, parts + [name], depth + 1))
    found.sort(key=lambda item: item[0].path)
    return found, skipped


def this_pc_configs(root: str) -> list[str]:
    """The configuration folders in this PC's user folder."""
    user = os.path.join(root, XUID_DIR)
    if not os.path.isdir(user):
        return []
    return sorted(n for n in os.listdir(user)
                  if os.path.isdir(os.path.join(user, n)) and not n.endswith((".new", ".gone")))


def plan_import(root: str, source: str) -> ImportPlan:
    """What importing `source` would do, writing nothing in the saves. The source is a ZIP (a launcher backup or any
    ZIP holding saves) or a folder (a whole old data folder, its 7952987A or saves folder, a user or configuration
    folder, one container). A ZIP is extracted to a staging folder beside `root` first: call apply_import or
    discard_import afterwards. Each container goes to this PC's user folder, in the configuration its source path
    names, else this PC's only one; NeedsConfiguration when neither says."""
    staging = ""
    if os.path.isfile(source):
        staging = os.path.join(os.path.dirname(root), "import.new")
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging)
        try:
            _extract_zip(source, os.path.join(staging, "zip"))
            found, skipped = find_containers(_start_of_saves(os.path.join(staging, "zip")))
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    elif os.path.isdir(source):
        start = os.path.abspath(_start_of_saves(source))
        found, skipped = find_containers(start, start.replace("\\", "/").split("/"))
    else:
        raise SaveError(f"{source} is neither a ZIP file nor a folder.")
    plan = ImportPlan(source, [], skipped, staging)
    try:
        if not found:
            raise SaveError("No saves found there. A save is a folder named <Name>~<16 hex digits> holding a v<N> "
                            "folder with a manifest.")
        mine = this_pc_configs(root)
        by_target: dict[str, ImportItem] = {}
        for c, config in found:
            if not config and len(mine) != 1:
                if mine:
                    raise NeedsConfiguration("The source does not say which configuration folder its saves belong "
                                             "to, and this PC has several.", several=True)
                raise NeedsConfiguration("The source does not say which configuration folder its saves belong to, "
                                         "and this PC has none yet. Start the game once, then import again.")
            config_dir = config or mine[0]
            target = os.path.join(root, XUID_DIR, config_dir, c.folder)
            if os.path.normcase(os.path.abspath(target)) == os.path.normcase(os.path.abspath(c.path)):
                plan.skipped.append((c.folder, "already in this PC's saves"))
                continue
            item = ImportItem(c, config_dir, bool(config), target, os.path.isdir(target))
            key = os.path.normcase(target)
            other = by_target.get(key)
            if other is not None:
                if other.container.modified >= c.modified:
                    item, other = other, item
                plan.skipped.append((other.container.folder, "an older copy of the same container"))
            by_target[key] = item
        if not by_target:
            raise SaveError("Nothing to import: the saves found there are this PC's own.")
        plan.items = sorted(by_target.values(), key=lambda i: (i.config, i.container.folder))
    except BaseException:
        discard_import(plan)
        raise
    return plan


def discard_import(plan: ImportPlan) -> None:
    """Removes what plan_import extracted (nothing for a folder source)."""
    if plan.staging:
        shutil.rmtree(plan.staging, ignore_errors=True)


def apply_import(root: str, backup_folder: str, plan: ImportPlan) -> str:
    """Puts the plan's containers in place. When one replaces a container already there, all the current saves are
    backed up first ('before-import'); returns that backup's path ('' if none was needed). Each container is copied
    to a staging folder beside `root` and moved in with one rename; a container it replaces is set aside first and
    removed once the new one is in (put back if the rename fails)."""
    staging = plan.staging or os.path.join(os.path.dirname(root), "import.new")
    try:
        if not plan.items:
            raise SaveError("Nothing to import.")
        before = ""
        if any(i.replaces for i in plan.items) and scan(root):
            before = backup(root, backup_folder, label="before-import")
        if not plan.staging:
            shutil.rmtree(staging, ignore_errors=True)
        copies = os.path.join(staging, "copy")
        os.makedirs(copies, exist_ok=True)
        staged = []
        for n, item in enumerate(plan.items):
            copy = os.path.join(copies, str(n))
            shutil.copytree(item.container.path, copy, ignore=shutil.ignore_patterns("*.new"))
            staged.append(copy)
        for item, copy in zip(plan.items, staged):
            os.makedirs(os.path.dirname(item.target), exist_ok=True)
            old = ""
            if os.path.isdir(item.target):
                old = unique_path(os.path.dirname(item.target), item.container.folder, ".gone")
                os.replace(item.target, old)
            try:
                os.replace(copy, item.target)
            except BaseException:
                if old:
                    os.replace(old, item.target)
                raise
            if old:
                shutil.rmtree(old, ignore_errors=True)
        return before
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------- changing saves

def _write_version(c: Container, blob_data: dict[int, bytes], name: str, display: str) -> int:
    """Commits v<highest+1> of container `c` the runtime's way (staged as .new, one rename): blobs from the newest
    readable version with `blob_data` laid over them. The old version stays."""
    if not c.version:
        raise SaveError("This container has no readable version.")
    number = c.highest + 1
    staged = os.path.join(c.path, f"v{number}.new")
    shutil.rmtree(staged, ignore_errors=True)
    os.makedirs(staged)
    try:
        for blob in c.blobs:
            if blob.index in blob_data:
                with open(os.path.join(staged, str(blob.index)), "wb") as f:
                    f.write(blob_data[blob.index])
            else:
                shutil.copyfile(blob.path, os.path.join(staged, str(blob.index)))
        with open(os.path.join(staged, MANIFEST), "wb") as f:
            f.write(build_manifest(name, display, [b.name for b in c.blobs]))
        os.rename(staged, os.path.join(c.path, f"v{number}"))
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return number


def duplicate(root: str, c: Container, new_name: str) -> str:
    """A copy of the container under `new_name`: its own folder (name and FNV hash), the manifest naming it. The
    display name follows when it was the container's name. Returns the new folder."""
    if not valid_container_name(new_name):
        raise SaveError("A container name has letters, digits and _ . - (and / before the last part), at most 256.")
    if not c.version:
        raise SaveError("This container has no readable version.")
    target = os.path.join(os.path.dirname(c.path), container_dir_name(new_name))
    if os.path.exists(target):
        raise SaveError(f"A container named {new_name} already exists.")
    staged = os.path.join(target, "v1.new")
    os.makedirs(staged)
    try:
        for blob in c.blobs:
            shutil.copyfile(blob.path, os.path.join(staged, str(blob.index)))
        display = new_name if c.display == c.name else c.display
        with open(os.path.join(staged, MANIFEST), "wb") as f:
            f.write(build_manifest(new_name, display, [b.name for b in c.blobs]))
        os.rename(staged, os.path.join(target, "v1"))
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def delete(c: Container, backup_folder: str) -> str:
    """Moves the container folder into `<backups>/deleted/` (nothing is erased); returns where it went."""
    folder = os.path.join(backup_folder, "deleted")
    os.makedirs(folder, exist_ok=True)
    target = unique_path(folder, f"{stamp()}-{c.folder}", "")
    shutil.move(c.path, target)
    return target


def export_blob(blob: Blob, destination: str) -> None:
    shutil.copyfile(blob.path, destination)


def import_blob(root: str, backup_folder: str, c: Container, blob: Blob, source: str) -> tuple[int, str]:
    """Replaces one blob with the bytes of `source` as a new version, after a backup of the container. Returns the
    new version number and the backup path. The blob's companion (the header blob) is not touched."""
    with open(source, "rb") as f:
        data = f.read()
    if not data:
        raise SaveError("The file is empty.")
    saved = backup(root, backup_folder, [c], label="before-import")
    return _write_version(c, {blob.index: data}, c.name, c.display), saved


# ---------------------------------------------------------------- looking at bytes

def entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte (8.0 is random: compressed or encrypted)."""
    if not data:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def hexdump(data: bytes, limit: int = 4096) -> str:
    lines = []
    for off in range(0, min(len(data), limit), 16):
        chunk = data[off:off + 16]
        hexes = " ".join(f"{b:02x}" for b in chunk).ljust(47)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{off:08x}  {hexes}  {text}")
    if len(data) > limit:
        lines.append(f"... {len(data) - limit} more bytes")
    return "\n".join(lines)


def strings(data: bytes, minimum: int = 6, limit: int = 400) -> list[str]:
    """Printable ASCII runs and UTF-16LE runs of at least `minimum` characters."""
    found = [m.group().decode("ascii") for m in re.finditer(rb"[ -~\t]{%d,}" % minimum, data)]
    found += [m.group().decode("utf-16-le") for m in
              re.finditer(rb"(?:[ -~]\x00){%d,}" % minimum, data)]
    return found[:limit]


def describe(data: bytes) -> dict:
    """What a blob is, from its bytes: `kind` (asav, text or unknown), `packed` (random-looking body), `entropy`,
    the ASAV header fields, and `editable` (always False: see docs/launcher.md)."""
    info: dict = {"size": len(data), "entropy": round(entropy(data), 2), "kind": "unknown", "packed": False,
                  "editable": False}
    if data[:4] == b"ASAV" and len(data) >= 0x170:
        version, kind, mode, _a, offset, packed_size, size = struct.unpack_from("<7I", data, 4)
        (when,) = struct.unpack_from("<Q", data, 0x20)
        info.update(kind="asav", version=version, asav_kind=kind, mode=mode, payload_offset=offset,
                    time=when, title=data[0x28:0x128].decode("utf-16-le", errors="replace").split("\0")[0],
                    slot=data[0x128:0x160].split(b"\0")[0].decode("ascii", errors="replace"))
        body = data[offset:]
        info["packed"] = mode == 3 or (len(body) > 256 and entropy(body) > 7.5)
        info["payload_entropy"] = round(entropy(body), 2)
    elif len(data) > 256 and entropy(data) > 7.5:
        info["packed"] = True
    elif data and all(b in b"\t\r\n" or 32 <= b < 127 for b in data[:512]):
        info["kind"] = "text"
    return info


def explain(info: dict) -> str:
    """One paragraph for the page."""
    if info["kind"] == "asav" and info["packed"]:
        return ("This save's body is packed (entropy %.2f of 8): compressed or encrypted, and the launcher does not "
                "try to decode it. Editing is not supported; backup, restore, duplicate and export still work."
                % info.get("payload_entropy", info["entropy"]))
    if info["kind"] == "asav":
        return ("Plain ASAV container (kind %s). Its header carries a checksum whose algorithm is not known "
                "(docs/saves.md), so values are not edited here; export the blob, change it, and import it "
                "(a backup is made and a new version written)." % info["asav_kind"])
    if info["packed"]:
        return "The bytes look compressed or encrypted (entropy %.2f of 8). Editing is not supported." % info["entropy"]
    return "No known format. The viewer is read-only; export and import replace the whole blob."

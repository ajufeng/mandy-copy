"""Check storage capacity for the unattended D3D12 run."""

import argparse
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import stat
import sys


GIB = 1024 ** 3
FULL_REPLAY_BYTES = 12 * GIB


class CapacityError(RuntimeError):
    """A required volume could not be checked or has insufficient free space."""


@dataclass
class Volume:
    directory: Path
    mount: str
    roles: list[str] = field(default_factory=list)
    floor: int = 0
    estimate: int = 0


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("commit_total", ctypes.c_size_t),
        ("commit_limit", ctypes.c_size_t),
        ("commit_peak", ctypes.c_size_t),
        ("physical_total", ctypes.c_size_t),
        ("physical_available", ctypes.c_size_t),
        ("system_cache", ctypes.c_size_t),
        ("kernel_total", ctypes.c_size_t),
        ("kernel_paged", ctypes.c_size_t),
        ("kernel_nonpaged", ctypes.c_size_t),
        ("page_size", ctypes.c_size_t),
        ("handle_count", wintypes.DWORD),
        ("process_count", wintypes.DWORD),
        ("thread_count", wintypes.DWORD),
    ]


def system_commit_limit_bytes():
    if os.name != "nt":
        raise CapacityError("The system commit target requires Windows.")
    performance = _PerformanceInformation()
    get_performance = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    get_performance.argtypes = (ctypes.POINTER(_PerformanceInformation), wintypes.DWORD)
    get_performance.restype = wintypes.BOOL
    if not get_performance(ctypes.byref(performance), ctypes.sizeof(performance)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not performance.commit_limit or not performance.page_size:
        raise CapacityError("Windows reported an invalid system commit limit.")
    return performance.commit_limit * performance.page_size


def system_directory():
    if os.name != "nt":
        return Path("/")
    drive = os.environ.get("SystemDrive", "")
    if len(drive) != 2 or not drive[0].isascii() or not drive[0].isalpha() or drive[1] != ":":
        raise CapacityError("SystemDrive is missing or invalid. Pass the Windows system volume with --system.")
    return Path(drive + "\\")


def windows_volume(directory):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    mount = ctypes.create_unicode_buffer(32768)
    guid = ctypes.create_unicode_buffer(64)
    for name, path, buffer in (
        ("GetVolumePathNameW", str(directory), mount),
        ("GetVolumeNameForVolumeMountPointW", None, guid),
    ):
        get_volume = getattr(kernel, name)
        get_volume.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_volume.restype = wintypes.BOOL
        if not get_volume(path if path is not None else mount.value, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
    return guid.value.lower(), mount.value


def volume_for(path):
    directory = Path(path).resolve(strict=True)
    details = directory.stat()
    if not stat.S_ISDIR(details.st_mode):
        raise NotADirectoryError(f"{directory} is not a directory")
    if os.name == "nt":
        identity, mount = windows_volume(directory)
    else:
        identity = details.st_dev
        mount = directory
        while mount.parent != mount and mount.parent.stat().st_dev == identity:
            mount = mount.parent
    return identity, str(mount), directory


def free_bytes(directory):
    if os.name != "nt":
        return shutil.disk_usage(directory).free
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_free_space = kernel.GetDiskFreeSpaceExW
    count_pointer = ctypes.POINTER(ctypes.c_ulonglong)
    get_free_space.argtypes = (wintypes.LPCWSTR, count_pointer, count_pointer, count_pointer)
    get_free_space.restype = wintypes.BOOL
    free = ctypes.c_ulonglong()
    if not get_free_space(str(directory), ctypes.byref(free), None, None):
        raise ctypes.WinError(ctypes.get_last_error())
    return free.value


def check_space(
    *,
    output,
    temp,
    cargo_target,
    system=None,
    extra_paths=(),
    runtime=False,
    full_replay=False,
    estimate_bytes=0,
    estimates=(),
    start_system_gib=8,
    stop_system_gib=4,
    start_work_gib=8,
    stop_work_gib=4,
    system_commit_target_gib=0,
    minimum_start_system_gib=0,
):
    """Return a capacity message per volume, or raise CapacityError.

    Estimate bytes are additional space reserved at preflight. The same volume
    uses the highest applicable floor plus the sum of its startup estimates.
    A system commit target reserves only the remaining gap on the system volume.
    The startup minimum bounds the combined system floor and commit reserve.
    """
    estimates = tuple(estimates)
    for label, count in (
        ("system startup floor", start_system_gib),
        ("system runtime floor", stop_system_gib),
        ("work startup floor", start_work_gib),
        ("work runtime floor", stop_work_gib),
        ("system commit target", system_commit_target_gib),
        ("minimum system startup space", minimum_start_system_gib),
        ("output estimate", estimate_bytes),
        *((f"estimate for {path}", count) for path, count in estimates),
    ):
        if not isinstance(count, int) or count < 0:
            raise CapacityError(f"The {label} must be a non-negative integer.")

    system_floor = (stop_system_gib if runtime else start_system_gib) * GIB
    work_floor = (stop_work_gib if runtime else start_work_gib) * GIB
    replay_bytes = FULL_REPLAY_BYTES if full_replay else 0
    system_role = "system/pagefile"
    system_estimate = 0
    if not runtime and system_commit_target_gib:
        try:
            commit_limit = system_commit_limit_bytes()
        except (OSError, CapacityError) as error:
            raise CapacityError(f"Cannot verify Windows system commit capacity: {error}") from error
        system_estimate = max(0, system_commit_target_gib * GIB - commit_limit)
        if system_estimate:
            system_role += f" with {system_estimate / GIB:.2f} GiB pagefile growth reserve"
    if not runtime:
        system_floor = max(system_floor, minimum_start_system_gib * GIB - system_estimate)
    locations = [
        (system_role, system if system is not None else system_directory(), system_floor, system_estimate),
        ("output", output, work_floor, estimate_bytes + replay_bytes),
        ("temporary files", temp, work_floor, 0),
        ("Cargo target", cargo_target, work_floor, 0),
        *(("additional work", path, work_floor, 0) for path in extra_paths),
        *(("estimated work", path, work_floor, count) for path, count in estimates),
    ]
    volumes = {}
    problems = []
    for role, path, floor, estimated in locations:
        try:
            if not path:
                raise ValueError("directory path is empty")
            identity, mount, directory = volume_for(path)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            problems.append(f"Cannot check {role} directory {path!s}: {error}. Verify the path and access.")
            continue
        volume = volumes.setdefault(identity, Volume(directory, mount))
        if role not in volume.roles:
            volume.roles.append(role)
        volume.floor = max(volume.floor, floor)
        if not runtime:
            volume.estimate += estimated

    statuses = []
    for volume in volumes.values():
        name = f"{volume.mount} ({', '.join(volume.roles)})"
        try:
            free = free_bytes(volume.directory)
        except OSError as error:
            problems.append(f"Cannot read free space on {name}: {error}. Verify access to the volume.")
            continue
        required = volume.floor + volume.estimate
        message = f"{name} has {free / GIB:.2f} GiB free, requires {required / GIB:.2f} GiB"
        if free < required:
            shortfall = required - free
            amount = f"{shortfall:,} bytes" if shortfall < GIB // 100 else f"{shortfall / GIB:.2f} GiB"
            problems.append(f"{message}. Free at least {amount} or relocate work.")
        else:
            statuses.append(message)
    if problems:
        raise CapacityError("Storage guard blocked the run. " + " ".join(problems))
    return statuses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", help="Windows system volume (defaults to SystemDrive)")
    parser.add_argument("--output", required=True, help="existing run output directory")
    parser.add_argument("--temp", required=True, help="existing temporary directory")
    parser.add_argument("--cargo-target", required=True, help="existing Cargo target directory")
    parser.add_argument("--path", dest="extra_paths", action="append", default=[], help="additional work directory")
    parser.add_argument("--runtime", action="store_true", help="check runtime floors without estimating future writes")
    parser.add_argument("--full-replay", action="store_true", help="reserve another 12 GiB on the output volume")
    parser.add_argument("--estimate-bytes", type=int, default=0, help="additional bytes to reserve on the output volume")
    parser.add_argument("--estimate", nargs=2, metavar=("PATH", "BYTES"), action="append", default=[])
    parser.add_argument("--start-system-gib", type=int, default=8)
    parser.add_argument("--stop-system-gib", type=int, default=4)
    parser.add_argument("--start-work-gib", type=int, default=8)
    parser.add_argument("--stop-work-gib", type=int, default=4)
    parser.add_argument(
        "--system-commit-target-gib", type=int, default=0,
        help="reserve unprovisioned Windows commit capacity on the system volume at preflight",
    )
    parser.add_argument(
        "--minimum-start-system-gib", type=int, default=0,
        help="lower bound on the system volume's combined startup floor and commit reserve",
    )
    options = vars(parser.parse_args(argv))
    try:
        options["estimates"] = [(path, int(count)) for path, count in options.pop("estimate")]
    except ValueError as error:
        parser.error(f"invalid --estimate byte count: {error}")
    try:
        for status in check_space(**options):
            print(status)
    except CapacityError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

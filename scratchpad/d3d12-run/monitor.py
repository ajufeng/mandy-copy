import ctypes as c
from ctypes import wintypes as w
import datetime as dt
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_space import capacity, read_manifest
from run_job import RunJob

STORAGE_INTERVAL = 0.5
DIAGNOSTIC_INTERVAL = 5

k = c.WinDLL("kernel32", use_last_error=True)
class Entry(c.Structure):
    _fields_ = [("size",w.DWORD),("usage",w.DWORD),("pid",w.DWORD),("heap",c.c_size_t),("module",w.DWORD),("threads",w.DWORD),("parent",w.DWORD),("priority",w.LONG),("flags",w.DWORD),("exe",w.WCHAR*260)]
k.CreateToolhelp32Snapshot.argtypes=[w.DWORD,w.DWORD]
k.CreateToolhelp32Snapshot.restype=w.HANDLE
for fn in [k.Process32FirstW,k.Process32NextW]:
    fn.argtypes=[w.HANDLE,c.POINTER(Entry)]
k.CloseHandle.argtypes=[w.HANDLE]
k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD]
k.OpenProcess.restype=w.HANDLE
k.GetProcessTimes.argtypes=[w.HANDLE,*[c.POINTER(w.FILETIME)]*4]
def ident(pid):
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:
        return None
    try:
        times=[w.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(handle,*(c.byref(t) for t in times)):
            return None
        tick = (times[0].dwHighDateTime<<32) | times[0].dwLowDateTime
        return tick
    finally:
        k.CloseHandle(handle)
def processes():
    snap=k.CreateToolhelp32Snapshot(2,0)
    if snap == c.c_void_p(-1).value:
        raise OSError(c.get_last_error(),"snapshot")
    entry=Entry()
    entry.size=c.sizeof(entry)
    found={}
    try:
        ok=k.Process32FirstW(snap,c.byref(entry))
        while ok:
            found[entry.pid]=(entry.parent,entry.exe)
            ok=k.Process32NextW(snap,c.byref(entry))
    finally:
        k.CloseHandle(snap)
    return found

def observe(folder, owned):
    procs=processes()
    seen={pid for pid,start in owned.items() if pid in procs and ident(pid)==start}
    for _ in range(6):
        more=0
        for pid,(parent,name) in procs.items():
            if parent in seen and pid not in seen:
                stamp=ident(pid)
                if stamp and stamp>=owned[parent]:
                    owned[pid]=stamp
                    seen.add(pid)
                    more+=1
        if not more:
            break
    active=[dict(ProcessId=pid,ParentProcessId=procs[pid][0],Name=procs[pid][1],Created=owned[pid]) for pid in seen]
    (folder/"active.json").write_text(json.dumps(active), encoding="utf8", newline="\n")
    others=[(pid,n) for pid,(_,n) in procs.items() if n.lower() in {"cargo.exe","rustc.exe","cmake.exe","cl.exe","link.exe"} and pid not in seen]
    if others:
        with (folder/"foreign-builds.txt").open("a", encoding="utf8", newline="\n") as f:
            print(dt.datetime.now(dt.timezone.utc).isoformat(),others,file=f)
    logs=[folder/"out.log",folder/"err.log",*(folder/"local/Leonida/logs").glob("play-*.log")]
    current={}
    for f in logs:
        try:
            with f.open("rb") as inp:
                current[str(f)]=inp.seek(0,2)
        except OSError:
            pass
    return current


def finish(folder, job, reason, terminate=True):
    if terminate:
        job.terminate()
    (folder / "end.txt").write_text(reason, encoding="utf-8", newline="\n")


def run_deadline(folder, born):
    minutes = read_manifest(folder).get("time_limit_minutes", 20)
    if type(minutes) is not int or not 1 <= minutes <= 90:
        raise ValueError("time_limit_minutes must be an integer from 1 to 90")
    deadline = born / 10_000_000 - 11_644_473_600 + minutes * 60
    stop_at = folder / "stop-at.txt"
    if stop_at.exists():
        configured_deadline = float(stop_at.read_text(encoding="utf-8-sig").strip())
        if not math.isfinite(configured_deadline):
            raise ValueError("stop-at.txt must contain a finite Unix timestamp")
        if configured_deadline < deadline:
            return configured_deadline, "configured stop time"
    return deadline, f"{minutes} minute limit"


def monitor(folder):
    root = int((folder / "pid.txt").read_text(encoding="utf-8-sig").strip())
    born = int((folder / "created.txt").read_text(encoding="utf-8-sig").strip())

    with RunJob.attach(root, born) as job:
        try:
            deadline, deadline_reason = run_deadline(folder, born)
        except (OSError, ValueError) as error:
            finish(folder, job, f"Invalid run deadline: {error}")
            return
        if (folder / "stop").exists() or time.time() >= deadline:
            finish(folder, job, "stopped before launch")
            return
        try:
            capacity(folder)
        except (OSError, ValueError, RuntimeError, TypeError) as error:
            finish(folder, job, f"Storage stop: {error}")
            return
        if (folder / "stop").exists() or time.time() >= deadline:
            finish(folder, job, "stopped before launch")
            return
        try:
            pending = folder / "guard-ready.tmp"
            pending.write_text(f"{root} {born}", encoding="ascii", newline="\n")
            pending.replace(folder / "guard-ready")
        except OSError as error:
            finish(folder, job, f"Could not open the worker gate: {error}")
            return

        owned = {root: born}
        last_growth = time.monotonic()
        next_diagnostic = last_growth
        signature = {}
        while True:
            if not job.active_processes():
                finish(folder, job, "exit", terminate=False)
                return
            if (folder / "stop").exists():
                finish(folder, job, "requested")
                return
            if time.time() >= deadline:
                finish(folder, job, deadline_reason)
                return
            # This reserve is checked twice per second. It is not a hard disk quota.
            try:
                capacity(folder, runtime=True)
            except (OSError, ValueError, RuntimeError, TypeError) as error:
                finish(folder, job, f"Storage stop: {error}")
                return
            now = time.monotonic()
            if now >= next_diagnostic:
                current = observe(folder, owned)
                if current != signature:
                    last_growth = now
                    signature = current
                if now - last_growth >= 180:
                    finish(folder, job, "no log growth for 180 seconds")
                    return
                next_diagnostic = now + DIAGNOSTIC_INTERVAL
            time.sleep(STORAGE_INTERVAL)


if __name__ == "__main__":
    monitor(Path(sys.argv[1]))

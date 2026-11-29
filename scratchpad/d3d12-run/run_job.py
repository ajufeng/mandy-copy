"""Own the Windows Job Object for one gated, unattended run."""

import ctypes
from ctypes import wintypes
import os


JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("per_process_time", ctypes.c_int64),
        ("per_job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t),
        ("active_processes", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    _fields_ = [
        ("times", ctypes.c_int64 * 4),
        ("page_faults", wintypes.DWORD),
        ("total_processes", wintypes.DWORD),
        ("active_processes", wintypes.DWORD),
        ("terminated_processes", wintypes.DWORD),
    ]


if os.name == "nt":
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _handle, _boolean, _dword = wintypes.HANDLE, wintypes.BOOL, wintypes.DWORD
    _filetime_ptr = ctypes.POINTER(wintypes.FILETIME)

    def _api(name, restype, *argtypes):
        function = getattr(_kernel, name)
        function.restype, function.argtypes = restype, argtypes
        return function

    _open_process = _api("OpenProcess", _handle, _dword, _boolean, _dword)
    _process_times = _api("GetProcessTimes", _boolean, _handle, *([_filetime_ptr] * 4))
    _wait = _api("WaitForSingleObject", _dword, _handle, _dword)
    _create_job = _api("CreateJobObjectW", _handle, ctypes.c_void_p, wintypes.LPCWSTR)
    _set_job = _api("SetInformationJobObject", _boolean, _handle, _dword, ctypes.c_void_p, _dword)
    _query_job = _api("QueryInformationJobObject", _boolean, _handle, _dword, ctypes.c_void_p, _dword, ctypes.c_void_p)
    _assign = _api("AssignProcessToJobObject", _boolean, _handle, _handle)
    _in_job = _api("IsProcessInJob", _boolean, _handle, _handle, ctypes.POINTER(_boolean))
    _terminate = _api("TerminateJobObject", _boolean, _handle, wintypes.UINT)
    _close = _api("CloseHandle", _boolean, _handle)


def _winerror(operation):
    code = ctypes.get_last_error()
    return OSError(None, f"{operation}: {ctypes.FormatError(code).strip()}", None, code)


def _check(function, *args):
    result = function(*args)
    if not result:
        raise _winerror(function.__name__)
    return result


def _creation_time(process):
    times = [wintypes.FILETIME() for _ in range(4)]
    _check(_process_times, process, *(ctypes.byref(value) for value in times))
    return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime


class RunJob:
    def __init__(self, handle):
        self._handle = handle

    @classmethod
    def attach(cls, root_pid, expected_filetime):
        """Contain the identified, gated root before it creates descendants."""
        if os.name != "nt":
            raise RuntimeError("Run containment requires Windows.")
        if type(root_pid) is not int or not 0 < root_pid <= 0xFFFFFFFF:
            raise RuntimeError("The gated run PID must be a positive Windows PID.")
        if type(expected_filetime) is not int or not 0 < expected_filetime < 2 ** 64:
            raise RuntimeError("The gated run needs its original Windows creation FILETIME.")

        access = PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        process = _check(_open_process, access, False, root_pid)
        try:
            if _creation_time(process) != expected_filetime:
                raise RuntimeError(f"PID {root_pid} does not match the gated run's creation FILETIME.")
            wait = _wait(process, 0)
            if wait == WAIT_OBJECT_0:
                raise RuntimeError(f"The gated run with PID {root_pid} has already exited.")
            if wait != WAIT_TIMEOUT:
                raise _winerror("WaitForSingleObject")

            # An unnamed, non-inheritable job disappears with its last supervisor handle.
            handle = _check(_create_job, None, None)
            try:
                limits = _ExtendedLimits()
                limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                info = JOB_OBJECT_EXTENDED_LIMIT_INFORMATION
                _check(_set_job, handle, info, ctypes.byref(limits), ctypes.sizeof(limits))
                _check(_assign, handle, process)

                member = wintypes.BOOL()
                _check(_in_job, process, handle, ctypes.byref(member))
                actual = _ExtendedLimits()
                _check(_query_job, handle, info, ctypes.byref(actual), ctypes.sizeof(actual), None)
                if not member.value or actual.basic.flags != JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE:
                    raise RuntimeError(f"Windows job containment is not in force for gated PID {root_pid}.")
                return cls(handle)
            except BaseException:
                _check(_close, handle)
                raise
        finally:
            _check(_close, process)

    def active_processes(self):
        accounting = _Accounting()
        _check(
            _query_job, self._handle, JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
            ctypes.byref(accounting), ctypes.sizeof(accounting), None,
        )
        return accounting.active_processes

    def terminate(self, exit_code=1):
        _check(_terminate, self._handle, exit_code)

    def close(self):
        if self._handle is not None:
            _check(_close, self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

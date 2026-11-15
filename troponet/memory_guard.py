"""Windows whole-process-tree memory guard for the experiment launcher (stdlib only).

No training imports occur before the child is assigned to a limited Job Object.
The guard does not change model settings, checkpoints, or other processes.
"""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import uuid

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parent
GIB = 2**30


class Performance(ct.Structure):
    _fields_ = [('cb', wt.DWORD)] + [(name, ct.c_size_t) for name in (
        'CommitTotal', 'CommitLimit', 'CommitPeak', 'PhysicalTotal',
        'PhysicalAvailable', 'SystemCache', 'KernelTotal', 'KernelPaged',
        'KernelNonpaged', 'PageSize')] + [(name, wt.DWORD) for name in (
        'HandleCount', 'ProcessCount', 'ThreadCount')]


class BasicLimits(ct.Structure):
    _fields_ = [('process_time', ct.c_longlong), ('job_time', ct.c_longlong),
                ('flags', wt.DWORD), ('min_working', ct.c_size_t),
                ('max_working', ct.c_size_t), ('active_processes', wt.DWORD),
                ('affinity', ct.c_size_t), ('priority', wt.DWORD),
                ('scheduling', wt.DWORD)]


class JobLimits(ct.Structure):
    _fields_ = [('basic', BasicLimits), ('io', ct.c_ulonglong * 6),
                ('process_memory', ct.c_size_t), ('job_memory', ct.c_size_t),
                ('peak_process', ct.c_size_t), ('peak_job', ct.c_size_t)]


def kernel():
    if os.name != 'nt':
        raise RuntimeError('This memory guard requires Windows; no unguarded fallback')
    return ct.WinDLL('kernel32', use_last_error=True)


def checked(ok):
    if not ok:
        raise ct.WinError(ct.get_last_error())
    return ok


def system_memory():
    api = kernel()
    api.K32GetPerformanceInfo.argtypes = [ct.POINTER(Performance), wt.DWORD]
    api.K32GetPerformanceInfo.restype = wt.BOOL
    info = Performance()
    info.cb = ct.sizeof(info)
    checked(api.K32GetPerformanceInfo(ct.byref(info), info.cb))
    return {'commit_used_gib': info.CommitTotal * info.PageSize / GIB,
            'commit_limit_gib': info.CommitLimit * info.PageSize / GIB,
            'commit_free_gib': (info.CommitLimit - info.CommitTotal) * info.PageSize / GIB,
            'physical_free_gib': info.PhysicalAvailable * info.PageSize / GIB}


def require_headroom(memory, limit_gib, reserve_gib, *, starting, free_ram_gib=1.5):
    # A configured process-tree cap is not a reservation of this many GiB.
    # run_guarded clamps the actual Job limit to currently available commit.
    required_commit = reserve_gib
    required_physical = float(free_ram_gib)
    if memory['commit_free_gib'] < required_commit or memory['physical_free_gib'] < required_physical:
        raise RuntimeError(
            f"Insufficient system memory: free commit={memory['commit_free_gib']:.2f} GiB "
            f"(need {required_commit:.2f}), free RAM={memory['physical_free_gib']:.2f} GiB "
            f"(need {required_physical:.2f}). Close unused applications before retrying.")


class MemoryJob:
    def __init__(self, limit_gib):
        self.api = kernel()
        declarations = {
            'CreateJobObjectW': ([ct.c_void_p, wt.LPCWSTR], wt.HANDLE),
            'SetInformationJobObject': ([wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD], wt.BOOL),
            'QueryInformationJobObject': ([wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p], wt.BOOL),
            'AssignProcessToJobObject': ([wt.HANDLE, wt.HANDLE], wt.BOOL),
            'IsProcessInJob': ([wt.HANDLE, wt.HANDLE, ct.POINTER(wt.BOOL)], wt.BOOL),
            'CloseHandle': ([wt.HANDLE], wt.BOOL),
        }
        for name, (args, result) in declarations.items():
            getattr(self.api, name).argtypes = args
            getattr(self.api, name).restype = result
        self.name = 'Local\\TroponetMemory_' + uuid.uuid4().hex
        self.handle = checked(self.api.CreateJobObjectW(None, self.name))
        limits = JobLimits()
        limits.basic.flags = 0x200 | 0x2000  # JOB_MEMORY | KILL_ON_JOB_CLOSE
        limits.job_memory = int(limit_gib * GIB)
        try:
            checked(self.api.SetInformationJobObject(self.handle, 9, ct.byref(limits), ct.sizeof(limits)))
        except BaseException:
            self.close()
            raise

    def assign(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            error = ct.get_last_error()
            member = wt.BOOL()
            checked(self.api.IsProcessInJob(int(process._handle), self.handle, ct.byref(member)))
            if not member.value:  # Child may already have assigned itself to this same job.
                raise ct.WinError(error)

    def peak_gib(self):
        limits = JobLimits()
        checked(self.api.QueryInformationJobObject(self.handle, 9, ct.byref(limits), ct.sizeof(limits), None))
        return limits.peak_job / GIB

    def close(self):
        if self.handle:
            checked(self.api.CloseHandle(self.handle))
            self.handle = None


def child_main(argv):
    # A Windows venv redirector can spawn the actual interpreter before the parent
    # assigns the redirector. Explicitly enroll the actual interpreter as well.
    api = kernel()
    api.OpenJobObjectW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
    api.OpenJobObjectW.restype = wt.HANDLE
    api.GetCurrentProcess.restype = wt.HANDLE
    api.IsProcessInJob.argtypes = [wt.HANDLE, wt.HANDLE, ct.POINTER(wt.BOOL)]
    api.IsProcessInJob.restype = wt.BOOL
    api.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    api.AssignProcessToJobObject.restype = wt.BOOL
    api.CloseHandle.argtypes = [wt.HANDLE]
    api.CloseHandle.restype = wt.BOOL
    handle = checked(api.OpenJobObjectW(0x0001 | 0x0004, False, argv[0]))
    try:
        current, member = api.GetCurrentProcess(), wt.BOOL()
        checked(api.IsProcessInJob(current, handle, ct.byref(member)))
        if not member.value and not api.AssignProcessToJobObject(handle, current):
            error = ct.get_last_error()
            checked(api.IsProcessInJob(current, handle, ct.byref(member)))
            if not member.value:
                raise ct.WinError(error)
    finally:
        checked(api.CloseHandle(handle))
    # Parent releases this barrier only after successful Job assignment.
    if sys.stdin.buffer.read(1) != b'G':
        raise SystemExit('Guard did not authorize child execution')
    script = Path(argv[1]).resolve()
    sys.argv = [str(script), *argv[2:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name='__main__')


def run_guarded(script, arguments, *, limit_gib, reserve_gib, emit, sample=system_memory, free_ram_gib=1.5):
    if not math.isfinite(limit_gib) or not 0 < limit_gib <= 20:
        raise ValueError('Job memory limit must be finite and within 20 GiB')
    if min(reserve_gib, free_ram_gib) < 0 or not all(math.isfinite(x) for x in (reserve_gib, free_ram_gib)):
        raise ValueError('Memory reserves must be finite and nonnegative')
    memory = sample()
    effective_limit = min(limit_gib, memory['commit_free_gib'] - reserve_gib)
    emit({'event': 'preflight', **memory, 'requested_limit_gib': limit_gib,
          'limit_gib': effective_limit, 'reserve_gib': reserve_gib})
    require_headroom(memory, limit_gib, reserve_gib, starting=True, free_ram_gib=free_ram_gib)
    if effective_limit < 2:
        raise RuntimeError(f'Only {effective_limit:.2f} GiB safely available for the CUDA worker; need at least 2 GiB')
    job, process = MemoryJob(effective_limit), None
    try:
        env = os.environ.copy()
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['TROPONET_MEMORY_GUARDED'] = job.name
        process = subprocess.Popen(
            [sys.executable, '-B', str(Path(__file__).resolve()), '--_child', job.name, str(script), *arguments],
            cwd=ROOT, env=env, stdin=subprocess.PIPE)
        job.assign(process)
        require_headroom(sample(), limit_gib, reserve_gib, starting=False, free_ram_gib=free_ram_gib)
        emit({'event': 'child_guarded', 'pid': process.pid, 'arguments': arguments})
        process.stdin.write(b'G')
        process.stdin.flush()
        process.stdin.close()
        while process.poll() is None:
            memory = sample()
            emit({'event': 'memory', **memory, 'job_peak_gib': job.peak_gib()})
            require_headroom(memory, limit_gib, reserve_gib, starting=False, free_ram_gib=free_ram_gib)
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        emit({'event': 'exit', 'code': process.returncode, 'job_peak_gib': job.peak_gib()})
        return process.returncode
    except BaseException as error:
        emit({'event': 'guard_stopped', 'reason': str(error),
              'recovery': 'Only a previously completed atomic checkpoint can be resumed.'})
        raise
    finally:
        job.close()  # Kills only this launch's assigned process tree, even if the guard fails.
        if process is not None:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:  # Also handles failure before assignment.
                process.kill()
            process.wait(timeout=10)


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Expected a finite positive number')
    return number


if __name__ == '__main__':
    if sys.argv[1:2] != ['--_child']:
        raise SystemExit('Use run.py for guarded execution')
    child_main(sys.argv[2:])

"""Shared runtime I/O, resource supervision, and checkpoint utilities for CICIDS2017."""
import os
import sys

THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE"), "1")
os.environ.update(THREADS)

import argparse
from contextlib import contextmanager
import csv
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
from importlib.metadata import version
import io
from itertools import chain
import json
import math
import msvcrt
from pathlib import Path
import re
import stat
import subprocess
import time
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parents[1] / ".venv_bench_py312/Scripts/python.exe"
GIB = 1024**3
POLL_S = 0.025
BLOCKED = re.compile(r"^(inner|sealed|test|\u5c01\u5b58|\u6d4b\u8bd5)", re.I)
SHA = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment():
    require(Path(sys.executable).resolve() == PYTHON.resolve() and sys.version_info[:3] == (3, 12, 0)
            and sys.dont_write_bytecode, "Use the locked Python 3.12.0 interpreter with -B")
    expected = {"numpy": "2.4.4", "scipy": "1.17.1", "scikit-learn": "1.9.0"}
    require(all(version(name) == pinned for name, pinned in expected.items()), "Package pin drift")


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--mode", choices=("synthetic", "real"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    return cli


def guard_path(path, root, *, child=True):
    path, root = Path(path), Path(root)
    require(path.is_relative_to(root) and (not child or path != root), f"Path outside allowed root: {path}")
    relative = path.relative_to(root)
    require(not any(part in ("..", ".") or ":" in part or part != part.rstrip(" .") or BLOCKED.search(part)
                    for part in relative.parts), f"Forbidden path: {path}")
    # lstat avoids following Windows junctions, symlinks, or other reparse points.
    for entry in (path, *path.parents[:len(relative.parts)]):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        require(not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, f"Path alias: {entry}")
    return path


def output_path(path):
    return guard_path(path.absolute(), HERE)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path, pin=None):
    raw = path.read_bytes()
    require(pin is None or hashlib.sha256(raw).hexdigest() == pin, f"JSON SHA-256 mismatch: {path}")
    return json.loads(raw)


@contextmanager
def atomic(path, *, sync=True):
    guard_path(path, HERE)
    if not path.parent.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            yield stream
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_bytes(path, raw):
    with atomic(path) as stream:
        stream.write(raw)


def write_json(path, value):
    write_bytes(path, json_bytes(value))


def write_npz(path, *, sync=True, **arrays):
    with atomic(path, sync=sync) as stream:
        np.savez(stream, **arrays)


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(path, stream.getvalue().encode("ascii"))


def hygiene(out=None):
    counts = dict.fromkeys(("bom", "u00b7", "u2022", "pyc", "pycache"), 0)
    paths = HERE.rglob("*") if out is None else chain(HERE.iterdir(), out.rglob("*"))
    for path in paths:
        if path.name.lower() == "__pycache__":
            counts["pycache"] += 1
        if path.suffix.lower() == ".pyc":
            counts["pyc"] += 1
        if path.suffix.lower() not in {".npz", ".npy", ".pyc", ".lock"} and path.is_file():
            guard_path(path, HERE)
            raw = path.read_bytes()
            counts["bom"] += int(raw.startswith(bytes((239, 187, 191))))
            counts["u00b7"] += raw.count(chr(183).encode())
            counts["u2022"] += raw.count(chr(8226).encode())
    return counts


@contextmanager
def file_lock(path, *, wait=False):
    guard_path(path, HERE)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def bind_run(out, track, mode):
    """Claim a dedicated directory while holding run.lock."""
    path = out / "RUN_IDENTITY.json"
    identity = dict(track=track, mode=mode)
    if path.exists():
        require(read_json(path) == identity, "Run directory belongs to another track or mode")
    else:
        write_json(path, identity)


def snapshot(roots):
    hashes = {}
    for name, root in roots.items():
        require(root.is_dir(), f"Missing protected directory: {root}")
        items = []
        for path in sorted(root.rglob("*")):
            info = path.lstat()
            items.append((path.relative_to(root).as_posix(), info.st_mode, info.st_size, info.st_mtime_ns))
        hashes[name] = hashlib.sha256(json_bytes(items)).hexdigest()
    return hashes


class AccessAudit:
    def __init__(self, mode, out, data, historical, blocked, history_names):
        self.mode, self.out = mode, output_path(out)
        self.data, self.historical, self.blocked = set(data), tuple(historical), blocked
        self.history_names = history_names
        self.real_data_opens = self.real_historical_opens = 0

    def install(self):
        sys.addaudithook(self.check)
        return self

    def check(self, event, args):
        if event == "open":
            value, _, flags = args
            if not isinstance(value, (str, bytes, os.PathLike)):
                return
            path = Path(os.fsdecode(value)).absolute()
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if path.is_relative_to(self.out):
                checked = guard_path(path, self.out, child=False)
                require(not any(self.blocked.search(part) for part in checked.relative_to(self.out).parts),
                        f"Cross-track path denied: {path}")
            elif writing:
                raise PermissionError(f"Write outside run directory: {path}")
            elif path in self.data:
                require(self.mode == "real", f"Real data denied: {path}")
                guard_path(path, path.parent)
                self.real_data_opens += 1
            elif (root := next((p for p in self.historical if path.is_relative_to(p)), None)) is not None:
                require(self.mode == "real" and self.history_names(path, root), f"Historical read denied: {path}")
                guard_path(path, root)
                self.real_historical_opens += 1
            elif path.is_relative_to(HERE) and path.parent != HERE:
                raise PermissionError(f"Read from another run directory denied: {path}")
            elif path.is_relative_to(HERE.parent) and any(self.blocked.search(p)
                                                          for p in path.relative_to(HERE.parent).parts):
                raise PermissionError(f"Cross-track workspace read denied: {path}")
            elif path.suffix.lower() in {".npz", ".npy"}:
                raise PermissionError(f"Unregistered array path: {path}")
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.chmod", "os.utime",
                       "os.link", "os.symlink", "os.truncate"}:
            values = args[:2] if event in {"os.rename", "os.link", "os.symlink"} else args[:1]
            for value in values:
                path = Path(os.fsdecode(value)).absolute()
                guard_path(path, self.out, child=False)

    def counts(self):
        return dict(real_data_opens=self.real_data_opens, real_historical_opens=self.real_historical_opens)


def checkpoint_hashes(path):
    return {ext: digest(path.with_suffix(f".{ext}")) for ext in ("npz", "json")}


def staged(path):
    return path.with_name(path.name + ".pending")


def save_model(path, metadata, arrays, *, sync=True):
    sidecar = path.with_suffix(".json")
    require(not any(p.exists() for p in (path, sidecar, staged(path), staged(sidecar))),
            f"Checkpoint already exists: {path}")
    write_npz(staged(path), sync=sync, **arrays)
    write_json(staged(sidecar), metadata | {"file_sha256": digest(staged(path))})
    os.replace(staged(path), path)
    os.replace(staged(sidecar), sidecar)


def load_ledger(out, mode, name, slots, counts, *, complete=False):
    path = out / name
    doc = read_json(path) if path.is_file() else dict(mode=mode, records={}) | counts({})
    rows = doc["records"]
    require(doc["mode"] == mode and set(rows) <= set(slots)
            and all(type(doc[k]) is int and doc[k] == v for k, v in counts(rows).items())
            and all(r["status"] in ("started", "committed") for r in rows.values()), "Fit ledger identity drift")
    require(sorted(r["sequence"] for r in rows.values()) == list(range(1, len(rows) + 1)), "Fit sequence drift")
    if complete:
        require(set(rows) == set(slots) and all(r["status"] == "committed" for r in rows.values()),
                "Fit ledger is incomplete")
    return doc


def reconcile(out, ledger, name):
    for identity, entry in ledger["records"].items():
        path = out / "models" / f"{identity}.npz"
        sidecar = path.with_suffix(".json")
        if entry["status"] == "committed":
            require(entry["sha256"] == checkpoint_hashes(path), f"Committed checkpoint changed: {identity}")
        else:
            array_in = path if path.is_file() else staged(path)
            meta_in = sidecar if sidecar.is_file() else staged(sidecar)
            require(array_in.is_file() and meta_in.is_file(), f"Reserved fit lacks a complete checkpoint: {identity}")
            meta = read_json(meta_in)
            require(meta["file_sha256"] == digest(array_in) and meta["model_id"] == identity
                    and meta["mode"] == ledger["mode"], f"Invalid recoverable checkpoint: {identity}")
            if array_in != path:
                os.replace(array_in, path)
            if meta_in != sidecar:
                os.replace(meta_in, sidecar)
            entry.update(status="committed", sha256=checkpoint_hashes(path))
    models = out / "models"
    if models.exists():
        for path in models.iterdir():
            if path.suffix in (".npz", ".json", ".pending"):
                require(path.stem in ledger["records"] and path.suffix != ".pending", f"Unbooked checkpoint: {path}")
    write_json(out / name, ledger)


def reserve_fit(out, read_ledger, name, counts, identity):
    with file_lock(out / "ledger.lock", wait=True):
        ledger = read_ledger()
        rows = ledger["records"]
        require(identity not in rows, f"Duplicate physical fit: {identity}")
        rows[identity] = dict(sequence=len(rows) + 1, status="started")
        write_json(out / name, ledger | counts(rows))


def commit_fit(out, read_ledger, name, path):
    hashes = checkpoint_hashes(path)
    with file_lock(out / "ledger.lock", wait=True):
        ledger = read_ledger()
        entry = ledger["records"][path.stem]
        require(entry["status"] == "started", f"Fit was not reserved: {path.stem}")
        entry.update(status="committed", sha256=hashes)
        write_json(out / name, ledger)


def command(script, mode, out, *options):
    return [str(PYTHON), "-B", str(HERE / script), "--mode", mode, "--out", str(out), *options]


def blocker_probe():
    require(not any(k == "sklearn" or k.startswith("sklearn.") for k in sys.modules), "Sklearn is already loaded")
    for name in ("sklearn", "sklearn.probe"):
        try:
            sys.meta_path[0].find_spec(name)
        except ImportError:
            continue
        raise ValueError(f"Import blocker did not reject {name}")
    try:
        __import__("sklearn")
    except ImportError:
        return
    raise ValueError("Sklearn import succeeded")


def read_archive(path, *, sidecar, expected_keys, keys=None):
    with path.open("rb") as stream:
        if sidecar is not None:
            require(SHA.fullmatch(sidecar) and hashlib.file_digest(stream, "sha256").hexdigest() == sidecar,
                    f"Artifact SHA-256 mismatch: {path}")
            stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            require(len(archive.files) == len(expected_keys) and set(archive.files) == expected_keys,
                    f"Artifact key mismatch: {path}, {archive.files}")
            data = {key: archive[key] for key in (keys if keys is not None else expected_keys)}
    if "metadata" in data:
        data["metadata"] = json.loads(data["metadata"].item())
    return data


def prediction(values, n, path, *, double=False):
    require(values.shape == (n,) and values.dtype in ((np.float64,) if double else (np.float32, np.float64))
            and np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
            f"Invalid prediction vector: {path}")
    return values.astype(np.float64, copy=False)


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def scaler_reference(x):
    """Recompute StandardScaler's corrected two-pass population moments in float64."""
    n = len(x)
    mean = np.sum(x, axis=0, dtype=np.float64) / n
    centered = x - mean
    correction = centered.sum(axis=0)
    np.square(centered, out=centered)
    var = (centered.sum(axis=0) - correction**2 / n) / n
    eps = np.finfo(np.float64).eps
    scale = np.where(var <= n * eps * var + (n * mean * eps)**2, 1.0, np.sqrt(var))
    return dict(scaler_mean=mean, scaler_var=var, scaler_scale=scale)


def recipe_error(expected, actual):
    diffs = []
    for key, value in expected.items():
        saved = actual[key]
        require(value.shape == saved.shape and value.dtype == saved.dtype and np.isfinite(saved).all(),
                f"Invalid preprocessing recipe: {key}")
        diffs.append(float(np.max(np.abs(value - saved))))
    return max(diffs)


class TableAudit:
    def __init__(self):
        self.int_mismatch = 0
        self.max_abs_diff = 0.0
        self.max_rel_diff = 0.0
        self.ranking_invariance = 0.0
        self.errors = []
        self.rows = {}

    def error(self, text):
        if len(self.errors) < 15:
            self.errors.append(text)

    def compare(self, path, expected, key, *, rank_fields=()):
        fields = set().union(*(row.keys() for row in expected))
        index = {tuple(str(row[k]) for k in key): row for row in expected}
        require(len(index) == len(expected), f"Duplicate reference identity: {path.name}")
        ranks = {}
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            require(set(headers) == fields and len(headers) == len(fields), f"Column mismatch: {path.name}")
            count = 0
            for actual in reader:
                count += 1
                identity = tuple(actual[k] for k in key)
                target = index.pop(identity, None)
                if target is None or None in actual:
                    self.error(f"Unexpected or duplicate row in {path.name}: {identity}")
                    continue
                for name, got in actual.items():
                    want = target.get(name)
                    if isinstance(want, float):
                        try:
                            diff = abs(float(got) - want)
                        except (ValueError, TypeError):
                            diff = math.inf
                        diff = diff if math.isfinite(diff) else math.inf
                        row_mean = target.get("mean")
                        scale = max(1.0, abs(want), abs(row_mean) if isinstance(row_mean, float) and math.isfinite(row_mean) else 0.0)
                        rel = diff / scale if math.isfinite(diff) else math.inf
                        self.max_abs_diff = max(self.max_abs_diff, diff)
                        self.max_rel_diff = max(self.max_rel_diff, rel)
                        if rel > 1e-12:
                            self.error(f"Numeric mismatch in {path.name}: {identity}/{name}")
                    else:
                        expected_text = str(want) if want is not None else ""
                        if got != expected_text:
                            self.int_mismatch += int(isinstance(want, (int, bool)))
                            self.error(f"Value mismatch in {path.name}: {identity}/{name}")
                if rank_fields:
                    model_key = tuple(actual[k] for k in key if k != "operating_point")
                    try:
                        rank = np.array([float(actual[m]) for m in rank_fields])
                        baseline = ranks.setdefault(model_key, rank)
                        diff = float(np.max(np.abs(rank - baseline)))
                        self.ranking_invariance = max(self.ranking_invariance, diff if math.isfinite(diff) else math.inf)
                    except (ValueError, TypeError):
                        self.error(f"Invalid ranking in {path.name}: {identity}")
        if index:
            self.error(f"Missing {len(index)} rows in {path.name}")
        self.rows[path.name] = count


def score_files(out, mode, tables, names, summary_name, **evidence):
    for name, rows in zip(names, tables, strict=True):
        write_csv(out / name, rows)
    result = dict(status="PASS", mode=mode, table_rows=dict(zip(names, map(len, tables), strict=True)),
                  table_sha256={name: digest(out / name) for name in names}, **evidence)
    write_json(out / summary_name, result)


def verify_tables(out, mode, tables, names, keys, summary_name, run, *, rank_fields=()):
    audit = TableAudit()
    for i, (name, rows, key) in enumerate(zip(names, tables, keys, strict=True)):
        audit.compare(out / name, rows, key, rank_fields=rank_fields if i == 1 else ())
    summary = read_json(out / summary_name)
    if (summary["status"] != "PASS" or summary["mode"] != mode or summary["table_rows"] != audit.rows
            or summary["table_sha256"] != {name: digest(out / name) for name in names}
            or run["summary_sha256"] != digest(out / summary_name)):
        audit.error("Summary or table digest mismatch")
    return audit


class MemoryCounters(ct.Structure):
    _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD)] + [
        (name, ct.c_size_t) for name in ("peak", "rss", "peak_paged", "paged", "peak_nonpaged",
                                        "nonpaged", "pagefile", "peak_pagefile")]


class BasicJobLimits(ct.Structure):
    _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
                ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t), ("active", wt.DWORD),
                ("affinity", ct.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD)]


class ExtendedJobLimits(ct.Structure):
    _fields_ = [("basic", BasicJobLimits), ("io", ct.c_uint64 * 6)] + [
        (name, ct.c_size_t) for name in ("process_memory", "job_memory", "peak_process", "peak_job")]


def winapi(dll, name, returns, *args):
    call = getattr(dll, name)
    call.restype, call.argtypes = returns, args
    return call


KERNEL = ct.WinDLL("kernel32", use_last_error=True)
MEMORY_INFO = winapi(ct.WinDLL("psapi", use_last_error=True), "GetProcessMemoryInfo",
                     wt.BOOL, wt.HANDLE, ct.POINTER(MemoryCounters), wt.DWORD)
CURRENT = winapi(KERNEL, "GetCurrentProcess", wt.HANDLE)
OPEN = winapi(KERNEL, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
CLOSE = winapi(KERNEL, "CloseHandle", wt.BOOL, wt.HANDLE)
CREATE_JOB = winapi(KERNEL, "CreateJobObjectW", wt.HANDLE, ct.c_void_p, wt.LPCWSTR)
SET_JOB = winapi(KERNEL, "SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD)
QUERY_JOB = winapi(KERNEL, "QueryInformationJobObject", wt.BOOL,
                   wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p)
ASSIGN_JOB = winapi(KERNEL, "AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
KILL_JOB = winapi(KERNEL, "TerminateJobObject", wt.BOOL, wt.HANDLE, wt.UINT)
RESUME_PROCESS = winapi(ct.WinDLL("ntdll"), "NtResumeProcess", wt.LONG, wt.HANDLE)


def memory(handle):
    counters = MemoryCounters()
    counters.cb = ct.sizeof(counters)
    if not MEMORY_INFO(handle, ct.byref(counters), counters.cb):
        raise ct.WinError(ct.get_last_error())
    return counters.rss, counters.peak


def peak_rss():
    return memory(CURRENT())[1]


class Job:
    """Attach a suspended child before it can create any descendants."""

    def __enter__(self):
        self.handle = CREATE_JOB(None, None)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        limits = ExtendedJobLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not SET_JOB(self.handle, 9, ct.byref(limits), ct.sizeof(limits)):
            error = ct.WinError(ct.get_last_error())
            CLOSE(self.handle)
            raise error
        return self

    def __exit__(self, *_):
        CLOSE(self.handle)

    def start(self, command):
        child = subprocess.Popen(command, creationflags=0x00000004)  # CREATE_SUSPENDED
        try:
            if not ASSIGN_JOB(self.handle, int(child._handle)):
                raise ct.WinError(ct.get_last_error())
            require(RESUME_PROCESS(int(child._handle)) == 0, "Cannot resume supervised child")
        except BaseException:
            child.kill()
            child.wait()
            raise
        return child

    def members(self):
        capacity = 32
        while True:
            buffer = ct.create_string_buffer(8 + ct.sizeof(ct.c_size_t) * capacity)
            if QUERY_JOB(self.handle, 3, buffer, len(buffer), None):
                count = wt.DWORD.from_buffer(buffer, 4).value
                return tuple((ct.c_size_t * count).from_buffer(buffer, 8))
            error = ct.get_last_error()
            if error != 234:  # ERROR_MORE_DATA
                raise ct.WinError(error)
            capacity *= 2

    def sample(self):
        current, peak = memory(CURRENT())
        for pid in self.members():
            handle = OPEN(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ct.get_last_error()
                if error not in (87, 1168):
                    raise ct.WinError(error)
                continue
            try:
                rss, high = memory(handle)
            except OSError:
                if pid in self.members():
                    raise
            else:
                current += rss
                peak = max(peak, high)
            finally:
                CLOSE(handle)
        return current, peak

    def terminate(self):
        if not KILL_JOB(self.handle, 1):
            raise ct.WinError(ct.get_last_error())

class ResourceMonitor:
    def __init__(self, job, started, cap, limits):
        self.job, self.started, self.cap, self.limits = job, started, cap, limits
        self.single = self.tree = 0
        self.paused = False

    def sample(self):
        tree, single = self.job.sample()
        self.single = max(self.single, single)
        self.tree = max(self.tree, tree, self.single)
        self.paused = tree >= (self.limits[3] if self.paused else self.limits[2])
        enforce_resources(self.result_fields(), self.cap, self.limits)

    def poll(self, child):
        status = child.poll()
        if status is not None:
            self.single = max(self.single, memory(int(child._handle))[1])
            self.sample()
            require(status == 0, f"Supervised process failed with status {status}")
        return status

    def wait(self, child):
        while True:
            self.sample()
            if self.poll(child) is not None:
                require(not self.job.members(), "Unexpected live Job Object members")
                return
            time.sleep(POLL_S)

    def result_fields(self):
        return dict(wall_s=time.perf_counter() - self.started, single_rss=self.single, tree_rss=self.tree,
                    poll_interval_s=POLL_S, wall_limit_s=self.cap)

    def result(self):
        self.sample()
        return self.result_fields()


def enforce_resources(resource, cap, limits):
    wall, single, tree = (resource[k] for k in ("wall_s", "single_rss", "tree_rss"))
    require(0 <= wall <= cap, f"Wall time limit exceeded: {wall:.3f} > {cap}")
    require(0 < single <= limits[0] and single <= tree <= limits[1],
            f"RSS limit exceeded: single={single}, tree={tree}")


def dispatch(job, monitor, worker, tasks, cap, *, wide=None):
    pending, running, issued = list(tasks), [], []
    max_live = max_wide = 0
    while pending or running:
        monitor.sample()
        running = [(task, p) for task, p in running if monitor.poll(p) is None]
        while pending and len(running) < cap and not monitor.paused:
            active_wide = sum(wide(t) for t, _ in running) if wide else 0
            index = next((i for i, task in enumerate(pending)
                          if not wide or not wide(task) or active_wide < 2), None)
            if index is None:
                break
            task = pending.pop(index)
            running.append((task, job.start(worker(task))))
            issued.append(task)
            max_live = max(max_live, len(running))
            max_wide = max(max_wide, active_wide + (wide(task) if wide else 0))
            monitor.sample()
        if pending or running:
            time.sleep(POLL_S)
    require(not job.members(), "Unexpected live workers")
    return dict(dispatched=issued, max_workers_observed=max_live, max_all_features_observed=max_wide)


def receipt_gate(out, mode, prep, run, ledger, ledger_name, counts, run_cap, limits):
    require(run["mode"] == prep["mode"] == mode and run["status"] == "PASS"
            and run["prep_sha256"] == digest(out / prep["name"])
            and run["ledger_sha256"] == digest(out / ledger_name)
            and run["ledger"] == counts(ledger["records"])
            and run["real_fits"] == (len(ledger["records"]) if mode == "real" else 0)
            and (mode != "synthetic" or run["real_data_opens"] == run["real_historical_opens"] == 0),
            "Run ledger or receipt drift")
    resource = run["resources"]
    cap = resource["wall_limit_s"]
    require(0 < cap <= run_cap, "Run budget drift")
    enforce_resources(resource, cap, limits)


def managed_verify(args, *, started, out, install_audit, replay, script, receipt, run_name, caps, limits):
    work = out / "_verify_replay.json"
    if args.replay:
        audit = install_audit(args.mode, out)
        try:
            result = replay(out, args.mode, audit)
        except Exception as exc:
            result = dict(status="FAIL", errors=[str(exc)])
        write_json(work, result | audit.counts())
        return 0
    with file_lock(out / "run.lock"):
        result = {}
        try:
            with Job() as job:
                monitor = ResourceMonitor(job, started, caps[0], limits)
                monitor.wait(job.start(command(script, args.mode, out, "--replay")))
                result = read_json(work)
                result["resources"] = monitor.result()
            result["combined_wall_s"] = read_json(out / run_name)["resources"]["wall_s"] + result["resources"]["wall_s"]
            require(result["combined_wall_s"] <= caps[1], "Combined wall limit exceeded")
        except Exception as exc:
            result.update(status="FAIL", errors=[*result.get("errors", []), str(exc)])
        finally:
            work.unlink(missing_ok=True)
        write_json(out / receipt, result | dict(mode=args.mode))
    if result["status"] != "PASS":
        print("\n".join(result.get("errors", [])), file=sys.stderr)
        return 1
    return 0

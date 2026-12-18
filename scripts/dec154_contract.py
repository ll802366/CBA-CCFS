"""DEC-154 frozen identities, storage, role gates, and publication schema."""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import contextlib
import csv
import ctypes as ct
from ctypes import wintypes as win
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import threading
import time
import warnings
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent
PYTHON = EXPERIMENTS.parent / ".venv_bench_py312/Scripts/python.exe"
STAGE = ROOT / "stage0_synthetic"
STAGE_RECEIPT = "STAGE0_DEC154_SELFTEST_RECEIPT.json"
SOURCES = ("dec154_contract.py", "run_dec154_ait_main_symmetric.py",
           "verify_dec154_independent.py", "selftest_dec154.py")
SPECS = ("CT229_TASK_SPEC.md", "DEC154_PREREGISTRATION_AND_LOCK.md")
SUMMARY = "DEC154_SUMMARY.json"
RECEIPT = "DEC154_RUN_RECEIPT.json"
VERIFY = "DEC154_INDEPENDENT_VERIFICATION.json"
TABLES = tuple(f"DEC154_TABLE{i}_{name}.csv" for i, name in enumerate((
    "AIT_MAIN_ALL_MODELS_LONG", "HEAD_TO_HEAD_SUMMARY_AND_PAIRED", "PER_BED_AND_FPR_BREACH_AUDIT",
    "SUBTYPE_RECALL_BREAKDOWN", "MASKS_STABILITY_EFFICIENCY_AND_11METHOD_CONTEXT",
    "MLP200_VS_HISTORICAL_MLP30_AND_DEC126_PARITY",
), 1))
SCIENCE = dict(scope_exposure_status="EXPOSED_HISTORICAL_DEVELOPMENT_VALIDATION",
               bed_or_closure_low_fpr_estimability="UNESTIMABLE_LOW_SUPPORT", N0_beds=2)
SEEDS = (42, 1024, 2025)
G, SHAP, HIST = "G_Full", "RF_XGB_SHAP15", "G_Full_HistMLP30"
CLFS = ("RF100", "HGB", "LR500", "MLP200")
HIST_CLF = dict(RF100="RF100", HGB="HGB", LR500="LR", MLP30="MLP")
HIST_ITERS = dict(zip(SEEDS, (25, 24, 22), strict=True))
WIDTH, K = 102, 15
BEDS = ("fox", "harrison", "russellmitchell", "santos", "shaw", "wardbeck", "wheeler", "wilson")
ROLES = dict(fit=(2, 4, 6, 7), cal=(0, 3), confirm=(1, 5))
COUNTS = dict(fit=1105572, cal=363263, confirm=451040)
SCHEMA = {"X_f32", "y", "bed_id", "subtype_id", "feature_names", "testbed_names", "subtype_names", "role_id_main"}
OPS = dict(strict_cal_benign_1pct=100, strict_cal_benign_0p5pct=200,
           strict_cal_benign_0p2pct=500, fixed_0p5=None)
PRIMARY, FIXED = next(iter(OPS)), "fixed_0p5"
PANELS = dict(cal="AIT_LTO_0", confirm="AIT_CONFIRM")
PPM = (2000, 5000, 10000)
RANK = ("ROC_AUC", "PR_AUC", *(f"flow_pAUC_{p}ppm" for p in PPM))
RATES = ("Acc", "Prec", "Rec", "F1", "Macro_F1", "MCC", "FPR", "FNR", "WCR", "WCR_ge10",
         "WCR_ge20", "Macro_Subtype_Recall", "CAL_FPR", "CAL_to_CONFIRM_FPR_shift")
COUNTERS = ("tp", "fp", "tn", "fn")
PARITY_FIELDS = (*RANK, *RATES, "threshold", "cal_n", "cal_fp", "cal_budget")
ERROR_FIELDS = {"FPR", "FNR", "CAL_FPR", "CAL_to_CONFIRM_FPR_shift"}
TOL = 1e-12
RSS_CAP, RUN_CAP, VERIFY_CAP = 6 * 1024**3, 420.0, 60.0
CAPS = dict(upstream=6, downstream=15, total=21)
FORBIDDEN = ("R38", "A1R", "A2", "sealed", "INNER", "ACI", "NF-ToN", "CICIoMT", "GeNIS", "GICAP")
DENIED = re.compile(r"(?<![a-z0-9])(?:r38|a1r|a2|sealed|inner|aci|nf[-_]ton|ciciomt|genis|gicap)(?![a-z0-9])", re.I)
ZIP_LOCAL = struct.Struct("<4s5H3I2H")
MASKS = {
    42: [0, 4, 16, 24, 25, 29, 34, 38, 54, 57, 60, 61, 94, 95, 100],
    1024: [4, 11, 24, 25, 28, 29, 35, 38, 42, 54, 60, 61, 62, 94, 95],
    2025: [0, 4, 11, 24, 25, 28, 29, 38, 45, 54, 57, 60, 61, 62, 94],
}
MASK_SHA = dict(zip(SEEDS, (
    "9143003e7b6b9e2b62db979f6141ad4527e4cb5667f49fcb0893f5348d93fe2f",
    "afe44a5a1b25e07eae23c5d7d255cd20cd5b48686efec9caba83782b2a812923",
    "4fb07b644175ad1b54d3b0f15e9fdbbd3028e809e9e16431f0104b4f9227db8b",
), strict=True))
DEC107 = EXPERIMENTS / "SA_AHFS_dec107_paper1_formal_experiments_20261210"
DEC126 = EXPERIMENTS / "SA_AHFS_dec126_ait_g_full_plan0_20261213/real_out"
DEC149 = EXPERIMENTS / "SA_AHFS_dec149_ui236_shap_primary_benchmark_6dom_20261216"
PINNED = {
    "cache": (DEC107 / "stage1_ait_clean_out/ait_clean_cache/ait_clean_102f.npz",
              "cadfe28729f7c1cd72983bce8d80aeb43470cb180f6c0d75093c9f2f9e83b51f"),
    "manifest": (DEC107 / "paper1_real_out/AIT_MAIN.json",
                 "41dde94fee7ebbcfdc41a50e5c03078a6408b25c1e1d6e9fd5fa0d4540cf8288"),
    "legacy": (DEC107 / "dec107_paper1_contract.py",
               "19c2c7d1bc11adb0b6717da4d957fdc9370f0f9ecdf26f33e144bd8ff2d1b52a"),
    "selector": (DEC149 / "dec149_tree_shap15.py",
                 "3a59fcf73d652eeb3d26d26f296d7840655484c97c46c5b136f668b61d9e3b36"),
    "table1": (DEC126 / "DEC126_TABLE1_AIT_CONFIRM_MAIN.csv",
               "4296da488a2a00d4ecca6a005fb3ae4ca1eef1297979b2c7b3d5c879c85a59de"),
    "table2": (DEC126 / "DEC126_TABLE2_AIT_LTO_UNSEEN_DEPLOYMENTS.csv",
               "7737aaa4de162663c9bbeaeee55a0f25cbf4ab90b694a2932650e8c449a63980"),
    "verification": (DEC126 / "DEC126_PLAN0_INDEPENDENT_VERIFICATION.json",
                     "b825b8d7a33756139fe71b1d2eb46c4053dc17e5b30ae9e21b9bc61384ecc2e4"),
}
for seed, pin in zip(SEEDS, (
    "d2373e60c5f0c68a664a5cff504820c3688c3bf23d61b839c0d06c0c64555376",
    "924190ea8ec23985feadebdf427668e803c536f5cdaada1b6db39ec642cbc281",
    "9718c3f907fb86cf79a139b32013e196acc97932ce9bad96782eb1d9f2fe5bc2",
), strict=True):
    PINNED[f"unit_{seed}"] = DEC126 / f"downstream/AIT_MAIN__s{seed}__k15.json", pin
PARAMS = {
    "RF100": dict(n_estimators=100, max_features=5, min_samples_leaf=4, class_weight=None),
    "HGB": dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=1.0, early_stopping=False),
    "LR500": dict(solver="lbfgs", C=1.0, max_iter=500),
    "MLP200": dict(hidden_layer_sizes=[64, 32], activation="relu", alpha=1e-4, batch_size=512,
                  learning_rate_init=1e-3, max_iter=200, early_stopping=False),
}
PARAMS["MLP30"] = PARAMS["MLP200"] | dict(max_iter=30)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_python():
    require(Path(sys.executable).resolve() == PYTHON.resolve() and sys.flags.dont_write_bytecode,
            "Use the locked Python environment with -B")


def config(clf, seed, *, historical=False):
    params = PARAMS[clf] | dict(random_state=seed)
    if clf == "RF100":
        params["n_jobs"] = 4
    return dict(arch=HIST_CLF.get(clf, clf) if historical else clf, params=params, sample_weight=None,
                scaler="StandardScaler" if clf.startswith(("LR", "MLP")) else None)


def without_jobs(cfg):
    return cfg | {"params": {k: v for k, v in cfg["params"].items() if k != "n_jobs"}}


def model_id(arm, seed, clf):
    return f"{arm}__s{seed}__{clf}"


def target_models():
    return [(arm, seed, clf) for arm in (G, SHAP, HIST) for seed in SEEDS
            for clf in (("MLP30",) if arm == HIST else CLFS)]


def mask_hash(mask):
    require(len(mask) == K and list(mask) == sorted(set(mask))
            and all(type(i) is int and 0 <= i < WIDTH for i in mask), f"Invalid mask {mask}")
    columns = set(mask)
    return hashlib.sha256(bytes(i in columns for i in range(WIDTH))).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
            + "\n").encode("ascii")


def seal(obj):
    require("canonical_sha256" not in obj, "Already sealed")
    return obj | {"canonical_sha256": hashlib.sha256(json_bytes(obj)).hexdigest()}


def read_json(path, *, sealed=False):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if sealed:
        payload = {k: v for k, v in obj.items() if k != "canonical_sha256"}
        require(seal(payload) == obj and raw == json_bytes(obj), f"Invalid seal: {path}")
    return obj


def atomic(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj, *, sealed=False):
    atomic(path, lambda stream: stream.write(json_bytes(seal(obj) if sealed else obj)))


def write_csv(path, rows):
    require(rows, f"Empty table {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: csv_value(v) for k, v in row.items()} for row in rows)
    raw = stream.getvalue().encode("utf-8")
    require(not unsafe_text(raw), f"Unsupported characters in {path}")
    atomic(path, lambda out: out.write(raw))


def csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json_bytes(value).decode("ascii").strip()
    if isinstance(value, bool):
        return str(value).lower()
    return value


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        require(fields and len(set(fields)) == len(fields), f"Invalid CSV header: {path}")
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows), f"Invalid CSV rows: {path}")
        return rows


def unsafe_text(raw):
    return any(value in raw for value in (b"\xef\xbb\xbf", b"\xc2\xb7", b"\xe2\x80\xa2"))


def hygiene():
    defects = []
    for base, dirs, files in os.walk(ROOT):
        for name in dirs:
            if name.lower() == "__pycache__":
                defects.append(str(Path(base, name)))
        for name in files:
            path = Path(base, name)
            if path.suffix.lower() == ".pyc":
                defects.append(str(path))
            elif path.suffix.lower() != ".npz" and path.stat().st_size:
                raw = path.read_bytes()
                try:
                    raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if unsafe_text(raw):
                    defects.append(str(path))
    require(not defects, f"Hygiene violations: {defects}")
    return 0


class PathAudit:
    """Process-wide read-only historical pins and write access confined to DEC-154 output."""

    def __init__(self, mode, out, pins=()):
        self.mode = mode
        self.out = out.resolve()
        self.read_paths = {p.resolve() for p in pins}
        self.libraries = tuple(Path(p).resolve() for p in {sys.prefix, sys.base_prefix})
        self.real_data_opens = 0
        self.denials = []
        self.extra_write = set()

    def add(self, path):
        path = path.resolve()
        parent = DEC126 / "models" if self.mode == "real" else STAGE / "fixtures/models"
        require(path.parent == parent and path.suffix in (".npz", ".sha256"), f"Unpinned model: {path}")
        self.read_paths.add(path)

    def check(self, path, writing=False, directory=False):
        if path is None or isinstance(path, int):
            return
        path = Path(os.fsdecode(path)).resolve()
        token = DENIED.search(str(path))
        if token:
            self.denials.append(token.group().lower())
            raise PermissionError(f"Forbidden DEC-154 path: {path}")
        if self.mode == "selftest" and path.suffix.lower() == ".npz" and not path.is_relative_to(STAGE):
            self.denials.append("non_synthetic_npz")
            raise PermissionError(f"Stage 0 requires synthetic array paths: {path}")
        if path.is_relative_to(self.out) or path in self.extra_write:
            return
        if writing and any(path.parent == p.parent and path.name.startswith(f".{p.name}.")
                           and path.suffix == ".tmp" for p in self.extra_write):
            return
        if not writing:
            if path.is_relative_to(ROOT) or path in self.read_paths:
                return
            if any(path.is_relative_to(base) for base in self.libraries):
                return
            if directory and any(p.parent == path for p in self.read_paths):
                return
            if str(path).lower() == str(Path(os.devnull).resolve()).lower():
                return
        raise PermissionError(f"Outside DEC-154 path allowlist: {path}")

    def hook(self, event, args):
        if event == "open":
            path, mode, flags = args
            writes = bool((flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            self.check(path, writes)
            if self.mode == "real" and isinstance(path, (str, bytes)) and os.fsdecode(path).lower().endswith(".npz"):
                if not Path(os.fsdecode(path)).resolve().is_relative_to(self.out):
                    self.real_data_opens += 1
        elif event in ("os.listdir", "os.scandir"):
            self.check(args[0], directory=True)
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.chmod", "os.utime"):
            self.check(args[0], writing=True)
        elif event == "os.rename":
            for path in args[:2]:
                self.check(path, writing=True)
        elif event in ("os.symlink", "os.link"):
            raise PermissionError("Links are outside the DEC-154 write contract")

    def install(self):
        sys.addaudithook(self.hook)
        return self


def paths(mode):
    require(mode in ("real", "selftest"), f"Invalid mode {mode}")
    out = ROOT / "real_out" if mode == "real" else STAGE / "run"
    return out, audit_paths(mode)


def audit_paths(mode):
    if mode == "real":
        return [p for p, _ in PINNED.values()]
    return [PINNED["selector"][0], STAGE / "fixtures"]


def read_pins(mode):
    if mode == "real":
        return PINNED
    base = STAGE / "fixtures"
    pins = read_json(base / "PINS.json", sealed=True)
    pins.pop("canonical_sha256")
    require(pins.keys() == PINNED.keys() - {"selector"}, "Synthetic pin inventory mismatch")
    result = {}
    for key, entry in pins.items():
        path = (base / entry["file"]).resolve()
        require(path.is_relative_to(base), "Synthetic pin path escaped its fixture directory")
        result[key] = path, entry["sha256"]
    return result | {"selector": PINNED["selector"]}


def snapshot(pins):
    result = {}
    for key, (path, expected) in sorted(pins.items()):
        stat = path.stat()
        actual = digest(path)
        require(actual == expected, f"Pinned bytes changed for {key}: {path}")
        result[key] = dict(bytes=stat.st_size, sha256=actual, mtime_ns=stat.st_mtime_ns)
    return result


class Cache:
    """The global bed routing index is available before FIT. Other members are role-gated."""

    def __init__(self, path, mode, phase):
        require(phase in ("select", "fit", "score", "verify"), "Invalid initial cache phase")
        self.path, self.mode, self.phase = path, mode, phase
        with self.archive() as (_, archive):
            listed = archive.namelist()
            require(len(listed) == len(SCHEMA) and set(listed) == {f"{key}.npy" for key in SCHEMA},
                    "Unexpected AIT cache members")
            self.beds = self.metadata(archive, "bed_id")
        self.nrows = len(self.beds)
        require(self.beds.dtype == np.uint8 and self.beds.ndim == 1
                and np.array_equal(np.unique(self.beds), np.arange(len(BEDS))), "Invalid AIT bed routing index")
        self.rows = {role: np.flatnonzero(np.isin(self.beds, ids)).astype("<i8") for role, ids in ROLES.items()}
        if mode == "real":
            require(self.nrows == sum(COUNTS.values()) and all(len(self.rows[r]) == n for r, n in COUNTS.items())
                    and np.all(self.beds[1:] >= self.beds[:-1]), "AIT real role sizes or layout changed")

    @contextlib.contextmanager
    def archive(self):
        # No Python read-ahead across the end of an approved role span.
        with self.path.open("rb", buffering=0) as stream, zipfile.ZipFile(stream) as archive:
            yield stream, archive

    @staticmethod
    def metadata(archive, key):
        with archive.open(f"{key}.npy") as stream:
            return np.lib.format.read_array(stream, allow_pickle=False)

    def dictionaries(self):
        with self.archive() as (_, archive):
            beds, features, subtypes = (self.metadata(archive, k).tolist()
                                        for k in ("testbed_names", "feature_names", "subtype_names"))
        require(beds == list(BEDS) and len(features) == len(set(features)) == WIDTH
                and len(subtypes) == len(set(subtypes)) and len(subtypes) > 0
                and (self.mode != "real" or len(subtypes) == 39), "AIT dictionaries changed")
        return features, subtypes

    def allow(self, role, member, width=None):
        if member == "X_f32":
            allowed = ((self.phase in ("select", "fit") and role == "fit")
                       or (self.phase == "predict" and role in PANELS and width == K))
            allowed &= self.phase != "fit" or width == K
        else:
            allowed = (member in ("y", "subtype_id")
                       and ((role == "fit" and self.phase in ("select", "fit", "verify") and member == "y")
                            or (role in PANELS and self.phase in ("score", "verify"))))
        require(allowed, f"Phase {self.phase} forbids {role}/{member}/{width}")

    def finish_fit(self):
        require(self.phase == "fit", "Prediction transition requires FIT")
        self.phase = "predict"

    def read(self, role, member, dtype, columns=None, offsets=None):
        self.allow(role, member, None if columns is None else len(columns))
        rows = self.rows[role]
        if offsets is not None:
            require(role == "fit" and offsets.dtype == np.dtype("<i8") and offsets.ndim == 1
                    and len(offsets) and offsets[0] >= 0 and offsets[-1] < len(rows)
                    and np.all(offsets[1:] > offsets[:-1]), "Invalid FIT-relative offsets")
            rows = rows[offsets]
        shape = (len(rows),) if columns is None else (len(rows), len(columns))
        result = np.empty(shape, dtype=dtype)
        cursor = 0
        for values in self.blocks(rows, member, dtype, columns):
            result[cursor:cursor + len(values)] = values
            cursor += len(values)
        require(cursor == len(result), "Row slice coverage drift")
        return result

    def blocks(self, rows, member, dtype, columns):
        # Follow the DEC-145 stored, row-major NPY slice pattern. Bulk reads
        # touch only authorized row spans and retain only requested columns.
        dtype = np.dtype(dtype)
        width = 1 if columns is None else WIDTH
        row_bytes = width * dtype.itemsize
        with self.archive() as (stream, archive):
            info = archive.getinfo(f"{member}.npy")
            require(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1, "Unsafe ZIP member")
            stream.seek(info.header_offset)
            header = ZIP_LOCAL.unpack(stream.read(ZIP_LOCAL.size))
            require(header[0] == b"PK\x03\x04" and header[3] == zipfile.ZIP_STORED
                    and stream.read(header[-2]) == info.filename.encode("ascii"), "ZIP local header mismatch")
            stream.seek(header[-1], 1)
            start = stream.tell()
            require(np.lib.format.read_magic(stream) == (1, 0), "Unexpected NPY version")
            shape, fortran, stored = np.lib.format.read_array_header_1_0(stream)
            offset = stream.tell()
            require(shape == ((self.nrows,) if columns is None else (self.nrows, WIDTH))
                    and not fortran and stored == dtype and info.file_size == offset - start + self.nrows * row_bytes,
                    f"Invalid NPY schema for {member}")
            capacity = 4 * 1024**2 // row_bytes
            boundaries = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)]
            for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
                for first in range(int(left), int(right), capacity):
                    count = min(capacity, right - first)
                    stream.seek(offset + int(rows[first]) * row_bytes)
                    raw = stream.read(count * row_bytes)
                    require(len(raw) == count * row_bytes, f"Truncated member {member}")
                    data = np.frombuffer(raw, dtype=dtype)
                    yield data if columns is None else data.reshape(count, WIDTH)[:, columns]

    def fit_y(self):
        y = self.read("fit", "y", "|i1")
        require(np.array_equal(np.unique(y), [0, 1]), "FIT must contain both classes")
        return y

    def labels(self):
        labels = {}
        for role in PANELS:
            rows = self.rows[role]
            y = self.read(role, "y", "|i1")
            subtype = self.read(role, "subtype_id", "<i2")
            require(np.array_equal(np.unique(y), [0, 1]) and np.all(subtype[y == 1] >= 0),
                    f"Invalid labels for {role}")
            labels[role] = dict(y=y, group=self.beds[rows], subtype=subtype, row=rows)
        return labels

    def selector_medians(self):
        self.allow("fit", "X_f32", WIDTH)
        columns = np.arange(WIDTH)
        needs_median = np.zeros(WIDTH, dtype=bool)
        for block in self.blocks(self.rows["fit"], "X_f32", "<f4", columns):
            require(not np.isinf(block).any(), "Infinite FIT predictor")
            needs_median |= np.isnan(block).any(axis=0)
        # Preserve exact float32 np.nanmedian even with NaNs. Limit retained
        # storage to eight FIT columns per pass and skip complete columns.
        missing = np.flatnonzero(needs_median)
        medians = np.zeros(WIDTH, dtype=np.float32)
        for first in range(0, len(missing), 8):
            cols = missing[first:first + 8]
            values = self.read("fit", "X_f32", "<f4", cols)
            medians[cols] = median_values(values, np.ones(len(cols), dtype=bool))
        return medians, missing.tolist()


def median_values(matrix, needs):
    medians = np.zeros(matrix.shape[1], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        for index in np.flatnonzero(needs):
            medians[index] = np.nanmedian(matrix[:, index])
    medians[np.isnan(medians)] = 0.0
    return medians


def impute(matrix, medians=None):
    if medians is None:
        medians = median_values(matrix, np.isnan(matrix).any(axis=0))
    require(matrix.dtype == np.float32 and medians.dtype == np.float32, "Imputation requires float32")
    for column, value in zip(matrix.T, medians, strict=True):
        column[np.isnan(column)] = value
        require(np.isfinite(column).all(), "Nonfinite imputed feature")
    return medians


def cohort_offsets(y, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for klass in (0, 1):
        offsets = np.flatnonzero(y == klass)
        take = min(len(offsets), 6000)
        chosen.extend(offsets if take == len(offsets) else rng.choice(offsets, take, replace=False))
    return np.asarray(sorted(chosen), dtype="<i8")


def label_hashes(labels):
    return {role: {key: array_sha(value) for key, value in record.items()} for role, record in labels.items()}


def probabilities(data, labels, *, historical=False):
    require(data.keys() == labels.keys(), "Probability roles changed")
    for role, values in data.items():
        require(values.shape == labels[role]["y"].shape
                and (values.dtype == np.float64 or (historical and values.dtype == np.float32))
                and np.isfinite(values).all() and np.all((values >= 0) & (values <= 1)),
                f"Invalid probabilities in {role}")

def history_inventory(mode, pins, audit):
    """Admit only model names and hashes referenced by the pinned unit JSONs."""
    history_root = DEC126 if mode == "real" else STAGE / "fixtures"
    model_pins = {}
    sidecar_pins = {}
    units = {}
    for seed in SEEDS:
        path, expected_sha = pins[f"unit_{seed}"]
        require(digest(path) == expected_sha, f"DEC-126 unit pin drift: {seed}")
        unit = read_json(path)
        require((unit["scope"], unit["method"], unit["seed"], unit["k"], unit["history_manifest_sha256"])
                == ("AIT_MAIN", G, seed, K, pins["manifest"][1])
                and set(unit["models"]) == set(HIST_CLF.values()), f"DEC-126 unit binding drift: {seed}")
        for clf, arch in HIST_CLF.items():
            record = unit["models"][arch]
            mask = record["mask"]
            sha = mask_hash(mask)
            require(sha == record["mask_sha256"] and record["canonical_method"] == G
                    and (mode != "real" or (mask == MASKS[seed] and sha == MASK_SHA[seed])),
                    f"DEC-126 frozen mask drift: {seed}/{clf}")
            name = f"AIT_MAIN__s{seed}__{arch}__{sha[:16]}.npz"
            require(record["source"] == name and record["origin"] == "new"
                    and re.fullmatch("[0-9a-f]{64}", record["file_sha256"]), "Invalid DEC-126 model pin")
            model = history_root / "models" / name
            sidecar = model.with_suffix(".sha256")
            for item in (model, sidecar):
                audit.add(item)
            stamp = sidecar.read_bytes()
            require(stamp.decode("ascii").strip() == record["file_sha256"],
                    f"Historical sidecar differs: {name}")
            key = model_id(G if clf != "MLP30" else HIST, seed, clf)
            model_pins[key] = model, record["file_sha256"]
            sidecar_pins[f"{key}:sidecar"] = sidecar, hashlib.sha256(stamp).hexdigest()
        require(all(r["mask"] == unit["models"]["RF100"]["mask"] for r in unit["models"].values()),
                f"DEC-126 masks differ within seed {seed}")
        units[seed] = unit
    return units, model_pins, sidecar_pins


def read_history(mode, pins, units, model_pins, hashes, fit_rows, labels, subtype_names):
    original = read_json(pins["manifest"][0])
    require((original["scope"], original["mode"], original["fit_rows"], original["label_hashes"], original["subtypes"])
            == ("AIT_MAIN", mode, fit_rows, hashes, subtype_names), "DEC-107 AIT_MAIN metadata mismatch")
    verified = read_json(pins["verification"][0])
    require(verified["status"] == "PASS" and verified["sklearn_imported"] is False, "DEC-126 admission failed")
    history = {}
    for seed, unit in units.items():
        require(unit["label_hashes"] == hashes, f"DEC-126 unit label mismatch: {seed}")
        for clf, arch in HIST_CLF.items():
            arm = HIST if clf == "MLP30" else G
            key = model_id(arm, seed, clf)
            path, sha = model_pins[key]
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == sha, f"DEC-126 bytes drift: {path.name}")
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as arrays:
                    require(len(arrays.files) == 4 and set(arrays.files) == {"mask", "metadata", "cal", "confirm"},
                            f"DEC-126 array schema drift: {path.name}")
                    meta = json.loads(str(arrays["metadata"]))
                    mask = arrays["mask"].tolist()
                    data = {role: arrays[role] for role in PANELS}
            require((meta["scope"], meta["mode"], meta["seed"], meta["clf"], meta["method"], meta["origin"],
                     meta["fit_rows"], meta["mask_sha256"], meta["label_hashes"])
                    == ("AIT_MAIN", mode, seed, arch, G, "new", fit_rows, mask_hash(mask), hashes)
                    and mask == unit["models"][arch]["mask"]
                    and without_jobs(meta["config"]) == without_jobs(config(clf, seed, historical=True)),
                    f"DEC-126 checkpoint compatibility failed: {path.name}")
            require(all(math.isfinite(meta[k]) and meta[k] >= 0 for k in ("fit_wall_s", "predict_wall_s")),
                    f"DEC-126 timing mismatch: {path.name}")
            if clf == "MLP30":
                require(meta["converged"] is True and not meta["convergence_warnings"]
                        and meta["n_iter"] == HIST_ITERS[seed], f"Historical MLP30 convergence mismatch: {seed}")
            probabilities(data, labels, historical=True)
            history[key] = (dict(arm=arm, seed=seed, clf=clf, mask=mask, config=config(clf, seed),
                                 origin="DEC126", source=path.name, file_sha256=sha, label_hashes=hashes,
                                 fit_wall_s=0.0, predict_wall_s=0.0, historical_fit_wall_s=meta["fit_wall_s"],
                                 historical_predict_wall_s=meta["predict_wall_s"], n_iter=meta["n_iter"],
                                 converged=meta["converged"]), data)
    return history


def checkpoint_paths(out, key):
    return out / "models" / f"{key}.npz", out / "models" / f"{key}.json"


def write_checkpoint(out, key, meta, data):
    array_path, meta_path = checkpoint_paths(out, key)
    require(not (array_path.exists() or meta_path.exists()), f"Checkpoint already exists: {key}")
    pending = meta_path.with_suffix(".pending")
    require(not pending.exists(), f"Unresolved checkpoint transaction: {key}")
    array_draft = array_path.with_suffix(".draft")
    require(not array_draft.exists(), f"Unresolved checkpoint draft: {key}")
    atomic(array_draft, lambda stream: np.savez(stream, mask=np.asarray(meta["mask"], dtype="<i8"), **data))
    write_json(pending, meta | dict(file_sha256=digest(array_draft)), sealed=True)
    os.replace(array_draft, array_path)
    os.replace(pending, meta_path)


def checkpoint_meta(out, key, *, recover=False):
    array_path, meta_path = checkpoint_paths(out, key)
    pending = meta_path.with_suffix(".pending")
    draft = array_path.with_suffix(".draft")
    if recover and pending.is_file():
        require(not meta_path.exists() and array_path.exists() != draft.exists(),
                f"Conflicting checkpoint transaction: {key}")
        info = read_json(pending, sealed=True)
        require(digest(array_path if array_path.exists() else draft) == info["file_sha256"],
                f"Checkpoint transaction checksum mismatch: {key}")
        if draft.exists():
            os.replace(draft, array_path)
        os.replace(pending, meta_path)
    require(not pending.exists() and not draft.exists(), f"Incomplete checkpoint transaction: {key}")
    require(array_path.exists() == meta_path.exists(), f"Unpaired checkpoint: {key}")
    return read_json(meta_path, sealed=True) if meta_path.exists() else None


def load_checkpoint(out, key, meta, labels):
    path, _ = checkpoint_paths(out, key)
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == meta["file_sha256"],
                f"Checkpoint hash mismatch: {key}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            require(len(archive.files) == 3 and set(archive.files) == {"mask", *PANELS}
                    and archive["mask"].dtype == np.dtype("<i8") and archive["mask"].tolist() == meta["mask"],
                    f"Checkpoint arrays changed: {key}")
            data = {role: archive[role] for role in PANELS}
    probabilities(data, labels)
    return data


def job_plan(masks):
    return [(SHAP, seed, "RF100") for seed in SEEDS if masks[SHAP][seed] != masks[G][seed]] + [
        (G, seed, "MLP200") for seed in SEEDS
    ] + [(SHAP, seed, clf) for clf in ("MLP200", "HGB", "LR500") for seed in SEEDS
         if masks[SHAP][seed] != masks[G][seed]]


@contextlib.contextmanager
def lock(path, *, wait=True):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as stream:
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                require(wait, f"Run lock already held: {path}")
                time.sleep(.03)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def ledger_rows(out):
    path = out / "FIT_LEDGER.jsonl"
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.is_file() else []


def ledger_state(rows, *, complete=False):
    starts, ends = {}, {}
    counts = dict(upstream=0, downstream=0, preprocess=0, total=0)
    for entry in rows:
        key = entry["fit_id"]
        if entry["event"] == "reserve":
            kind = entry["kind"]
            require(kind in ("upstream", "downstream", "preprocess") and key not in starts,
                    f"Invalid or repeated fit reservation: {key}")
            starts[key] = entry
            counts[kind] += 1
            counts["total"] = counts["upstream"] + counts["downstream"]
            require(all(counts[k] <= cap for k, cap in CAPS.items()), "Fit cap would be exceeded")
        else:
            require(entry["event"] in ("complete", "failed") and key in starts and key not in ends
                    and math.isfinite(entry["wall_s"]) and entry["wall_s"] >= 0, f"Invalid fit completion: {key}")
            ends[key] = entry
    if complete:
        require(starts.keys() == ends.keys() and all(k["event"] == "complete" for k in ends.values()),
                "Incomplete or failed fit ledger")
    return starts, ends, counts


def recorded_fit(out, fit_id, details, operation):
    path = out / "FIT_LEDGER.jsonl"

    def append(entry):
        with lock(out / "_fit.lock"):
            rows = ledger_rows(out) + [entry]
            ledger_state(rows)
            atomic(path, lambda stream: stream.write(b"".join(map(json_bytes, rows))))

    append(dict(event="reserve", fit_id=fit_id, **details))
    started = time.perf_counter()
    event = "failed"
    try:
        result = operation()
        event = "complete"
        return result
    finally:
        append(dict(event=event, fit_id=fit_id, wall_s=time.perf_counter() - started))


def check_fit_bindings(out, selectors, metas, jobs, fit_rows):
    starts, ends, counts = ledger_state(ledger_rows(out), complete=True)
    expected = {}
    for seed, selection in selectors.items():
        require(selection["upstream_fits"] == ["SHAP_RF300", "SHAP_XGB300"], f"Selector fit binding: {seed}")
        for tag in selection["upstream_fits"]:
            key = f"select:s{seed}:{tag}"
            expected[key] = dict(event="reserve", fit_id=key, kind="upstream", seed=seed, estimator=tag,
                                 shape=selection["selector_fit_shape"],
                                 fit_offsets_sha256=selection["selector_fit_offsets_sha256"])
    for arm, seed, clf in jobs:
        key = model_id(arm, seed, clf)
        meta = metas[key]
        fields = dict(model=key, seed=seed, mask_sha256=mask_hash(meta["mask"]), shape=[fit_rows, K])
        expected[key] = dict(event="reserve", fit_id=key, kind="downstream", config=config(clf, seed), **fields)
        require(meta["fit_id"] == key and meta["fit_wall_s"] == ends[key]["wall_s"], f"Fit timing binding: {key}")
        preprocess = f"{key}:StandardScaler" if config(clf, seed)["scaler"] else None
        require(meta["preprocess_fit_id"] == preprocess, f"Scaler binding: {key}")
        if preprocess:
            expected[preprocess] = dict(event="reserve", fit_id=preprocess, kind="preprocess",
                                        config=dict(copy=True, with_mean=True, with_std=True), **fields)
    require(starts == expected, "Fit ledger does not match the computed plan and checkpoints")
    return counts


def windows_api(dll, name, result, *arguments):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, arguments
    return fn


class WindowsBudget:
    """Enforce a job-wide native memory limit and sample process-tree working sets."""

    def __init__(self, started, seconds):
        require(os.name == "nt", "DEC-154 requires Windows JobObject accounting")
        self.started, self.seconds = started, seconds
        self.finished = threading.Event()
        self.sample_lock = threading.Lock()
        self.peak_rss = self.peak_commit = 0
        self.commit_cap = RSS_CAP - 128 * 1024**2

        class Basic(ct.Structure):
            _fields_ = [("proc_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", win.DWORD),
                        ("ws_min", ct.c_size_t), ("ws_max", ct.c_size_t), ("active", win.DWORD),
                        ("affinity", ct.c_size_t), ("priority", win.DWORD), ("scheduling", win.DWORD)]

        class Extended(ct.Structure):
            _fields_ = [("basic", Basic), ("io", ct.c_uint64 * 6), ("process_commit", ct.c_size_t),
                        ("job_commit", ct.c_size_t), ("peak_process_commit", ct.c_size_t),
                        ("peak_job_commit", ct.c_size_t)]

        class Processes(ct.Structure):
            _fields_ = [("assigned", win.DWORD), ("count", win.DWORD), ("pids", ct.c_size_t * 128)]

        class Memory(ct.Structure):
            _fields_ = [("cb", win.DWORD), ("faults", win.DWORD)] + [
                (name, ct.c_size_t) for name in ("peak", "rss", "a", "b", "c", "d", "e", "f")]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        bind = lambda name, result, *args: windows_api(kernel, name, result, *args)
        self.close = bind("CloseHandle", win.BOOL, win.HANDLE)
        self.terminate = bind("TerminateJobObject", win.BOOL, win.HANDLE, win.UINT)
        create = bind("CreateJobObjectW", win.HANDLE, ct.c_void_p, win.LPCWSTR)
        configure = bind("SetInformationJobObject", win.BOOL, win.HANDLE, win.INT, ct.c_void_p, win.DWORD)
        query = bind("QueryInformationJobObject", win.BOOL, win.HANDLE, win.INT, ct.c_void_p, win.DWORD, ct.c_void_p)
        assign = bind("AssignProcessToJobObject", win.BOOL, win.HANDLE, win.HANDLE)
        current = bind("GetCurrentProcess", win.HANDLE)()
        open_process = bind("OpenProcess", win.HANDLE, win.DWORD, win.BOOL, win.DWORD)
        memory = bind("K32GetProcessMemoryInfo", win.BOOL, win.HANDLE, ct.c_void_p, win.DWORD)
        self.job = create(None, None)
        if not self.job:
            raise ct.WinError(ct.get_last_error())
        limits = Extended(basic=Basic(flags=0x200), job_commit=self.commit_cap)
        if not configure(self.job, 9, ct.byref(limits), ct.sizeof(limits)) or not assign(self.job, current):
            error = ct.WinError(ct.get_last_error())
            self.close(self.job)
            raise error

        def sample():
            with self.sample_lock:
                processes = Processes()
                stats = Extended()
                if not query(self.job, 3, ct.byref(processes), ct.sizeof(processes), None) or not query(
                        self.job, 9, ct.byref(stats), ct.sizeof(stats), None):
                    raise ct.WinError(ct.get_last_error())
                rss, peak = 0, 0
                for pid in processes.pids[:processes.count]:
                    handle = current if pid == os.getpid() else open_process(0x1000 | 0x10, False, pid)
                    if not handle:
                        if ct.get_last_error() in (87, 1168):
                            continue
                        raise ct.WinError(ct.get_last_error())
                    try:
                        counters = Memory(cb=ct.sizeof(Memory))
                        if memory(handle, ct.byref(counters), counters.cb):
                            rss += counters.rss
                            peak = max(peak, counters.peak)
                        elif ct.get_last_error() not in (5, 6, 87, 299, 1168) or pid == os.getpid():
                            raise ct.WinError(ct.get_last_error())
                    finally:
                        if handle != current:
                            self.close(handle)
                self.peak_rss = max(self.peak_rss, rss, peak)
                self.peak_commit = max(self.peak_commit, stats.peak_job_commit)

        self.sample = sample

    def check(self):
        require(time.perf_counter() - self.started < self.seconds, "DEC-154 hard wall deadline")
        require(self.peak_rss < RSS_CAP and self.peak_commit <= self.commit_cap, "DEC-154 hard memory ceiling")

    def __enter__(self):
        def monitor():
            while not self.finished.is_set():
                try:
                    self.sample()
                    self.check()
                except Exception as error:
                    print(f"DEC-154 watchdog: {error}", file=sys.stderr, flush=True)
                    self.terminate(self.job, 125)
                    os._exit(125)
                self.finished.wait(.05)

        self.watcher = threading.Thread(target=monitor, name="dec154-resource-watchdog", daemon=True)
        self.watcher.start()
        return self

    def facts(self):
        self.sample()
        self.check()
        return dict(wall_s=time.perf_counter() - self.started, peak_tree_rss_bytes=self.peak_rss,
                    peak_job_commit_bytes=self.peak_commit, job_memory_limit_bytes=self.commit_cap)

    def __exit__(self, *_):
        self.finished.set()
        self.watcher.join()
        self.close(self.job)

def summarize(rows, fields):
    stats = {}
    for field in fields:
        values = [row[field] for row in rows if row.get(field) is not None]
        n = len(values)
        mean = math.fsum(values) / n if n else None
        stats.update({
            f"{field}_mean": mean,
            f"{field}_std": math.sqrt(math.fsum((v - mean)**2 for v in values) / (n - 1)) if n > 1 else None,
            f"{field}_worst_seed_min": min(values, default=None),
        })
        if field in ERROR_FIELDS:
            stats[f"{field}_worst_seed_max"] = max(values, default=None)
    return stats


def cards(engine, records, labels, subtype_names):
    long, beds, slices = [], [], []
    for arm, seed, clf in target_models():
        key = model_id(arm, seed, clf)
        if key not in records:
            continue
        meta, scores = records[key]
        score_hashes = {role: array_sha(values) for role, values in scores.items()}
        ident = dict(scope="AIT_MAIN", arm=arm, seed=seed, classifier=clf, k=K,
                     model=key, model_origin=meta["origin"], mask_sha256=mask_hash(meta["mask"]))
        certificates = {op: engine.calibrate(scores["cal"], labels["cal"]["y"], denominator)
                        for op, denominator in OPS.items()}
        for role, panel in PANELS.items():
            labels_role = labels[role]
            selections = [("pooled", slice(None))] + [
                (BEDS[bed], labels_role["group"] == bed) for bed in ROLES[role]]
            operations = OPS if role == "confirm" else (FIXED,)
            for bed, keep in selections:
                y, subtypes = labels_role["y"][keep], labels_role["subtype"][keep]
                values = scores[role][keep]
                ranking = engine.rank(values, y)
                for op in operations:
                    cert = certificates[op]
                    threshold = cert["threshold"]
                    goal = 1 / OPS[op] if OPS[op] is not None else .01
                    result, by_subtype = engine.point(values, y, subtypes, threshold)
                    point = dict(panel=panel, testbed=bed, operating_point=op,
                                 shares_AIT_MAIN_model_and_CAL_role=role == "cal")
                    row = ident | point | ranking | result | cert | dict(
                        samples=len(y), positives=int(np.count_nonzero(y)), target_alpha=goal,
                        CAL_to_CONFIRM_FPR_shift=result["FPR"] - cert["CAL_FPR"]
                        if role == "confirm" and result["FPR"] is not None else None,
                        fpr_breach_target=result["FPR"] > goal if result["FPR"] is not None else None,
                        score_sha256=score_hashes[role])
                    (long if bed == "pooled" else beds).append(row)
                    if role == "confirm" and bed == "pooled":
                        for code, (support, hits) in sorted(by_subtype.items()):
                            require(0 <= code < len(subtype_names), "Subtype ID exceeds the dictionary")
                            slices.append(ident | point | dict(subtype_id=code, subtype=subtype_names[code],
                                                               support=support, true_positives=hits,
                                                               recall=hits / support))
    return long, beds, slices


def historical_parity(long, beds, older_tables):
    evidence = []
    max_error = 0.0
    for panel, op, old in zip(("AIT_CONFIRM", "AIT_LTO_0"), (PRIMARY, FIXED), older_tables, strict=True):
        by_key = {(r["classifier"], r["testbed"]): r for r in old if r["scope"] == "AIT_MAIN"
                  and r["panel"] == panel and r["operating_point"] == op and r["method"] == G and r["k"] == "15"}
        required_beds = ("pooled", *(BEDS[i] for i in ROLES["confirm" if panel == "AIT_CONFIRM" else "cal"]))
        require(set(by_key) == {(clf, bed) for clf in HIST_CLF.values() for bed in required_beds},
                f"Historical parity panel inventory mismatch: {panel}")
        for clf, bed in sorted(by_key):
            old_row = by_key[clf, bed]
            new = [r for r in long + beds if r["model_origin"] == "DEC126" and r["panel"] == panel
                   and r["operating_point"] == op and r["testbed"] == bed and HIST_CLF[r["classifier"]] == clf]
            require(len(new) == 3 and {r["seed"] for r in new} == set(SEEDS)
                    and old_row["shares_AIT_MAIN_model"] == "true", "Historical parity seed inventory mismatch")
            for field in ("samples", "positives"):
                require(all(r[field] == int(old_row[field]) for r in new), f"Historical {field} mismatch")
            require(int(old_row["n_seeds"]) == len(new), "Historical n_seeds mismatch")
            stats = summarize(new, PARITY_FIELDS)
            compared, maximum = 0, 0.0
            for field, value in stats.items():
                if field not in old_row:
                    require(panel == "AIT_LTO_0" and field.startswith(
                        ("CAL_FPR_", "CAL_to_CONFIRM_FPR_shift_")), f"Missing DEC-126 metric {field}")
                    continue
                other = old_row[field]
                # On LTO_0, historical fixed-threshold rows carried no CAL certificate.
                if panel == "AIT_LTO_0" and field.startswith(("cal_n_", "cal_fp_", "cal_budget_")):
                    value = None
                require((value is None) == (other == ""), f"Historical nullability mismatch: {panel}/{field}")
                if value is not None:
                    error = abs(value - float(other))
                    require(error <= TOL, f"DEC-126 parity failed: {panel}/{clf}/{bed}/{field} = {error}")
                    maximum = max(maximum, error)
                    compared += 1
            max_error = max(max_error, maximum)
            evidence.append(dict(row_type="DEC126_parity", panel=panel, testbed=bed, operating_point=op,
                                 shares_AIT_MAIN_model_and_CAL_role=panel == PANELS["cal"],
                                 classifier=next(k for k, v in HIST_CLF.items() if v == clf),
                                 historical_classifier=clf, n_seeds=3, fields_checked=compared, max_abs_diff=maximum,
                                 seeds=list(SEEDS), reused_models=3 if clf != "MLP" else 0, status="PASS"))
    return evidence, max_error


def comparisons(long, a, b, classifiers):
    reference = {(r["arm"], r["classifier"], r["seed"], r["panel"], r["operating_point"]): r for r in long}
    pairs = []
    for panel, ops in (("AIT_CONFIRM", OPS), ("AIT_LTO_0", (FIXED,))):
        for op in ops:
            location = dict(panel=panel, operating_point=op, shares_AIT_MAIN_model_and_CAL_role=panel == PANELS["cal"])
            for field in (*RANK, *RATES, "threshold", *COUNTERS):
                sign = -1 if field in ERROR_FIELDS or field in ("fp", "fn") else 1
                for group, members in classifiers.items():
                    seed_delta = []
                    for seed in SEEDS:
                        paired = [(reference[a, ca, seed, panel, op][field],
                                   reference[b, cb, seed, panel, op][field]) for ca, cb in members]
                        valid = [(x, y) for x, y in paired if x is not None and y is not None]
                        left = math.fsum(x for x, _ in valid) / len(valid) if len(valid) == len(members) else None
                        right = math.fsum(y for _, y in valid) / len(valid) if left is not None else None
                        delta = left - right if left is not None else None
                        seed_delta.append(delta)
                        verdict = ("unavailable" if delta is None else "tie" if abs(delta) <= TOL else
                                   "win" if sign * delta > 0 else "loss")
                        pairs.append(location | dict(row_type="paired_seed", metric=field,
                                          classifier=group, seed=seed, left_arm=a, right_arm=b, left_value=left,
                                          right_value=right, delta=delta, favorable_sign=sign, result=verdict))
                    valid = [d for d in seed_delta if d is not None]
                    worst = min((sign * d for d in valid), default=None)
                    worst_seed = next((i for i, d in enumerate(seed_delta)
                                       if d is not None and sign * d <= worst + TOL), None)
                    pairs.append(location | dict(row_type="summary", metric=field,
                                      classifier=group, left_arm=a, right_arm=b, n_seeds=len(valid),
                                      mean_delta=math.fsum(valid) / len(valid) if valid else None,
                                      worst_seed=SEEDS[worst_seed] if worst_seed is not None else None,
                                      worst_seed_delta=seed_delta[worst_seed] if worst_seed is not None else None,
                                      favorable_sign=sign, wins=sum(sign*d > TOL for d in valid),
                                      ties=sum(abs(d) <= TOL for d in valid),
                                      losses=sum(sign*d < -TOL for d in valid)))
    return pairs


def bed_table(long, beds):
    groups = {(r["model"], r["panel"], r["operating_point"]): [] for r in long}
    for row in beds:
        groups[row["model"], row["panel"], row["operating_point"]].append(row)
    result = []
    for row in long:
        group = groups[row["model"], row["panel"], row["operating_point"]]
        hits = sum(r["fpr_breach_target"] is True for r in group)
        result.extend([dict(row_type="per_bed", breach_beds=hits, evaluated_beds=len(group)) | r for r in group])
        result.append(dict(row_type="per_model_breach_count", breach_beds=hits, evaluated_beds=len(group)) | row)
    for panel in PANELS.values():
        for denominator in (500, 200, 100):
            result.append(dict(row_type="testbed_level_low_fpr", scope="AIT_MAIN", panel=panel, testbed="pooled",
                               status=SCIENCE["bed_or_closure_low_fpr_estimability"],
                               target_alpha=1 / denominator, floor=2 // denominator,
                               shares_AIT_MAIN_model_and_CAL_role=panel == PANELS["cal"]))
    return result


def subtype_table(slices):
    groups = {}
    for row in slices:
        key = row["arm"], row["classifier"], row["operating_point"], row["subtype_id"]
        groups.setdefault(key, []).append(row)
    means = []
    for (arm, clf, op, code), rows in groups.items():
        require({r["seed"] for r in rows} == set(SEEDS), "Subtype seeds changed")
        means.append(dict(row_type="mean_across_seeds", scope="AIT_MAIN", panel="AIT_CONFIRM", arm=arm,
                          classifier=clf, operating_point=op, subtype_id=code, subtype=rows[0]["subtype"],
                          support=rows[0]["support"], n_seeds=len(rows),
                          mean_recall=math.fsum(r["recall"] for r in rows) / len(rows)))
    return [dict(row_type="seed_subtype") | r for r in slices] + means


def context_table(long, selectors, records, masks, features, history_table, counts):
    from itertools import combinations

    rows = []
    for arm, per_seed in masks.items():
        for seed, mask in per_seed.items():
            selection = selectors[seed] if arm == SHAP else {}
            rows.append(dict(row_type="mask", arm=arm, seed=seed, columns=mask, mask_sha256=mask_hash(mask),
                             features=[features[i] for i in mask], selection_wall_s=selection.get("selection_wall_s", 0),
                             selector_fit_offsets_sha256=selection.get("selector_fit_offsets_sha256"),
                             upstream_fits=len(selection.get("upstream_fits", []))))
        for i, j in combinations(SEEDS, 2):
            x, y = set(per_seed[i]), set(per_seed[j])
            rows.append(dict(row_type="cross_seed", arm=arm, seed=i, peer_seed=j,
                             overlap=len(x & y), union=len(x | y), jaccard=len(x & y) / len(x | y)))
    for seed in SEEDS:
        x, y = set(masks[G][seed]), set(masks[SHAP][seed])
        rows.append(dict(row_type="cross_arm", arm=G, peer_arm=SHAP, seed=seed,
                         overlap=len(x & y), union=len(x | y), jaccard=len(x & y) / len(x | y),
                         identical=x == y))
    for key, (meta, _) in records.items():
        rows.append(dict(row_type="model_efficiency", model=key, arm=meta["arm"], seed=meta["seed"],
                         classifier=meta["clf"], origin=meta["origin"], source=meta.get("source"),
                         fit_wall_s=meta["fit_wall_s"], predict_wall_s=meta["predict_wall_s"],
                         historical_fit_wall_s=meta.get("historical_fit_wall_s"),
                         historical_predict_wall_s=meta.get("historical_predict_wall_s"),
                         downstream_fits=int(meta["origin"] == "fit"), preprocess_fits=int(bool(meta.get("preprocess_fit_id"))),
                         n_iter=meta.get("n_iter"), converged=meta.get("converged")))
    rows.append(dict(row_type="total_fits", upstream_fits=counts["upstream"],
                     downstream_fits=counts["downstream"], preprocess_fits=counts["preprocess"],
                     total_fits=counts["total"]))
    historical = [r for r in history_table if r["scope"] == "AIT_MAIN" and r["panel"] == "AIT_CONFIRM"
                  and r["testbed"] == "pooled" and r["operating_point"] == PRIMARY and r["k"] == "15"]
    require(len(historical) == 40 and len({r["method"] for r in historical}) == 10
            and len({(r["method"], r["classifier"]) for r in historical}) == 40
            and {r["classifier"] for r in historical} == set(HIST_CLF.values()), "DEC-126 context size changed")
    for row in historical:
        if (row["method"], row["classifier"]) == (G, "MLP"):
            continue  # G_Full MLP200 is the primary context row. MLP30 remains in TABLE6.
        item = {k: (float(v) if v else None) for k, v in row.items()
                if k.endswith(("_mean", "_std", "_worst_seed_min", "_worst_seed_max"))}
        rows.append(dict(row_type="11_method_context", panel="AIT_CONFIRM", testbed="pooled", operating_point=PRIMARY,
                         method=row["method"], classifier={"LR": "LR500", "MLP": "MLP30"}.get(
                             row["classifier"], row["classifier"]), context_classifier={"LR": "LR500", "MLP": "MLP"}.get(
                             row["classifier"], row["classifier"]), source="DEC126_TABLE1",
                         k=K, n_seeds=int(row["n_seeds"]), samples=int(row["samples"]),
                         positives=int(row["positives"])) | item)
    for arm, clf in [(SHAP, clf) for clf in CLFS] + [(G, "MLP200")]:
        subset = [r for r in long if (r["arm"], r["classifier"], r["panel"], r["operating_point"])
                  == (arm, clf, "AIT_CONFIRM", PRIMARY)]
        require(len(subset) == 3, "Context seed count drift")
        rows.append(dict(row_type="11_method_context", panel="AIT_CONFIRM", testbed="pooled", operating_point=PRIMARY,
                         method=arm, classifier=clf, context_classifier="MLP" if clf == "MLP200" else clf,
                         model_variant="G_Full_MLP200" if arm == G else None,
                         source="DEC154_TABLE1", k=K, n_seeds=3, samples=subset[0]["samples"],
                         positives=subset[0]["positives"]) | summarize(subset, PARITY_FIELDS))
    return rows


def publication(long, beds, slices, selectors, records, masks, features, older, counts):
    parity, error = historical_parity(long, beds, older)
    comparison_groups = {clf: [(clf, clf)] for clf in CLFS} | {"macro_4_clf": [(clf, clf) for clf in CLFS]}
    historical_comparison = comparisons(long, G, HIST, {"MLP200_vs_MLP30": [("MLP200", "MLP30")]})
    for row in historical_comparison:
        if "seed" in row:
            seed = row["seed"]
            old, _ = records[model_id(HIST, seed, "MLP30")]
            new, _ = records[model_id(G, seed, "MLP200")]
            row.update(mlp30_variant="MLP30_natural_converged", mlp30_n_iter=old["n_iter"],
                       mlp200_n_iter=new["n_iter"], mlp200_converged=new["converged"])
    tables = (long, comparisons(long, G, SHAP, comparison_groups), bed_table(long, beds),
              subtype_table(slices), context_table(long, selectors, records, masks, features, older[0], counts),
              parity + historical_comparison)
    return [[row | SCIENCE for row in table] for table in tables], error


def known_artifacts(out, jobs):
    pathnames = [*TABLES, SUMMARY, "FIT_LEDGER.jsonl", *(f"select_s{seed}.json" for seed in SEEDS)]
    for arm, seed, clf in jobs:
        pathnames.extend(p.relative_to(out).as_posix() for p in checkpoint_paths(out, model_id(arm, seed, clf)))
    return sorted(pathnames)


def aliases(records, masks):
    for seed in SEEDS:
        if masks[G][seed] == masks[SHAP][seed]:
            for clf in CLFS:
                source = model_id(G, seed, clf)
                meta, data = records[source]
                key = model_id(SHAP, seed, clf)
                require(key not in records, f"Duplicated alias {key}")
                records[key] = (meta | dict(arm=SHAP, origin="identical_mask_alias", source=source,
                                            fit_wall_s=0.0, predict_wall_s=0.0, preprocess_fit_id=None), data)


def model_index(records):
    return {key: dict(arm=meta["arm"], seed=meta["seed"], classifier=meta["clf"], origin=meta["origin"],
                      source=meta.get("source"), file_sha256=meta["file_sha256"], mask_sha256=mask_hash(meta["mask"]),
                      prediction_sha256={role: array_sha(score) for role, score in data.items()})
            for key, (meta, data) in records.items()}

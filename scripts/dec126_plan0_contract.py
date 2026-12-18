"""Plan 0 protocol, bounded source I/O, checkpoint transactions and fit accounting."""

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import time
import types
import warnings
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
D107 = EXP / "SA_AHFS_dec107_paper1_formal_experiments_20261210"
HISTORY = D107 / "paper1_real_out"
CACHE = D107 / "stage1_ait_clean_out/ait_clean_cache/ait_clean_102f.npz"
RECEIPT107 = HISTORY / "DEC107_VERIFICATION_RECEIPT.json"
CODE107 = D107 / "dec107_paper1_contract.py"
RUN107 = D107 / "run_dec107_paper1_experiments.py"
TAIL = EXP / "SA_AHFS_dec115_tail_mechanism_audit_20261212/dec115_tail_weights.py"
SELECTOR = EXP / "SA_AHFS_dec103_paper_grade_fs_20261209/tlsg_fs_selector.py"
SAMPLING = EXP / ("SA_AHFS_dec102_tmpc_fs_sampling_fix_20261209/"
                  "tmpc_fs_selector_dec102_sampling_fix.py")
CACHE_BYTES = 792_922_723
PINS = {
    CACHE: "cadfe28729f7c1cd72983bce8d80aeb43470cb180f6c0d75093c9f2f9e83b51f",
    TAIL: "5c9cc5e666c08ac026e77f454ab15306def0ab16605269452680b73cdcb8f316",
    SELECTOR: "b9a1ceaa617619f9738b2aa2b42d8776e53177fc7bab2fbd3a82f63167d318ee",
    SAMPLING: "257d70502698e35d4cfb217bb8b3b37a586f6d35403b02d4eb87d50b7793b5f6",
    RECEIPT107: "278fcd2b087412aa249d45f5930860c8f69fddc4a670d94d82681bab884262ac",
    CODE107: "19c2c7d1bc11adb0b6717da4d957fdc9370f0f9ecdf26f33e144bd8ff2d1b52a",
    RUN107: "167bd03baaecae8d98d6f4ae669350dcdc4d8536265fa18e3612cbef520a2959",
}
SHA = re.compile(r"[0-9a-f]{64}\Z")
if not all(SHA.fullmatch(value) for value in PINS.values()):
    raise RuntimeError("Malformed pinned SHA-256")

ROLES = {
    "AIT_MAIN": dict(fit=(2, 4, 6, 7), cal=(0, 3), confirm=(1, 5)),
    "AIT_LTO_1": dict(fit=(0, 3, 4, 6), holdout=(2, 7)),
    "AIT_LTO_2": dict(fit=(0, 2, 3, 7), holdout=(4, 6)),
}
SCOPES = tuple(ROLES)
LPT = ("AIT_MAIN", "AIT_LTO_2", "AIT_LTO_1")
BEDS = ("fox", "harrison", "russellmitchell", "santos", "shaw", "wardbeck", "wheeler", "wilson")
COUNTS = dict(AIT_MAIN=(1_105_572, 363_263, 451_040), AIT_LTO_1=(927_833, 541_002),
              AIT_LTO_2=(904_265, 564_570))
SEEDS, KS, WIDTH = (42, 1024, 2025), (15, 25), 102
CLFS = ("RF100", "HGB", "LR", "MLP")
BASELINES = ("ANOVA_F", "MI", "mRMR", "CSS", "ReliefF", "L1_LR", "RF_MDI", "Random")
HIST_METHODS = ("TLSG_FS_AS", *BASELINES)
G = "G_Full"
FORBIDDEN_ARM = "TLSG_GlobalDedup"
ORDERS = (G, "G_NoCluster", "G_RF_Clustered", "G_HGB_Clustered", "G_C1_Global", "G_C2_BenignOnly")
CLUSTERS = ("C4", "C1_Global", "C2_BenignOnly")
PPMS = (2000, 5000, 10000)
CAL_FIELDS = ("CAL_FPR", "CAL_to_CONFIRM_FPR_shift")
METRICS = ("ROC_AUC", "PR_AUC", *(f"flow_pAUC_{p}ppm" for p in PPMS), "Acc", "Prec", "Rec",
           "F1", "Macro_F1", "MCC", "FPR", "FNR", "WCR", "WCR_ge10", "WCR_ge20",
           "Macro_Subtype_Recall", *CAL_FIELDS)
ERROR_METRICS = {"FPR", "FNR", *CAL_FIELDS}
TOL = 1e-12
CAPS = dict(upstream=36, downstream=72, total=108)
MAX_WORKERS, HIST_WORKERS = 4, 6
WORKER_CAP, TREE_CAP, LAUNCH_MARGIN = 2_684_354_560, 10_737_418_240, int(8.5 * 1024**3)
WALL_CAP, VERIFY_RESERVE, TOTAL_WALL = 3360.0, 240.0, 3600.0
TABLES = tuple(f"DEC126_TABLE{i}_{name}.csv" for i, name in enumerate((
    "AIT_CONFIRM_MAIN", "AIT_LTO_UNSEEN_DEPLOYMENTS", "SUBTYPE_RECALL_BREAKDOWN",
    "WIN_TIE_LOSS_AND_RANKS", "STABILITY_MASKS_AND_ABLATION_PREVIEW",
    "EFFICIENCY_AND_CONCURRENCY"), 1))
SUMMARY = "DEC126_PLAN0_SUMMARY.json"
RUNTIME = "DEC126_PLAN0_RUNTIME_RECEIPT.json"
VERIFICATION = "DEC126_PLAN0_INDEPENDENT_VERIFICATION.json"
INDEX = "MANIFEST_INDEX.json"
LEDGER = "FIT_LEDGER.jsonl"
PLAN = "RUN_PLAN.json"
WALL = "WALL_BUDGET.json"
STAGE0 = "STAGE0_DEC126_PLAN0_SELFTEST_RECEIPT.json"
IMPLEMENTATION = "CT210_CODEX_IMPLEMENTATION_RECEIPT.md"
MODULES = (
    "dec126_plan0_contract.py", "dec126_plan0_training.py", "run_dec126_plan0.py",
    "dec126_plan0_evidence.py", "score_dec126_plan0.py", "verify_dec126_plan0_independent.py",
    "selftest_dec126_plan0.py",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def targets(scope):
    return tuple(role for role in ROLES[scope] if role != "fit")


def history_arms():
    return tuple((method, k) for k in KS for method in HIST_METHODS) + (("All_features", WIDTH),)


def slot_key(seed, clf, method, k):
    return f"{seed}:{clf}:{method}__k{k}"


def mask_sha(mask):
    cols = list(mask)
    require(cols and cols == sorted(set(cols)) and all(type(j) is int and 0 <= j < WIDTH for j in cols),
            f"Invalid canonical feature mask: {cols}")
    bits = bytearray(WIDTH)
    for col in cols:
        bits[col] = 1
    return hashlib.sha256(bits).hexdigest()


def require_g_full(method):
    require(method == G, f"Downstream selection must be {G}: {method}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_bytes(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[path], f"Pinned SHA-256 drift: {path}")
    return data


def load_code(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(verified_bytes(path), str(path), "exec"), module.__dict__)
    return module


def setup_legacy():
    return load_code(CODE107, "dec126_pinned_dec107_contract")


def check_history_receipt(receipt):
    require(receipt.get("status") == "PASS" and receipt.get("max_float_diff") == 0.0
            and receipt.get("sklearn_imported") is False and receipt.get("models_checked") == 2360,
            "DEC-107 verification receipt gate failed")


def check_real_pins():
    for source in (TAIL, SELECTOR, SAMPLING, CODE107, RUN107):
        verified_bytes(source)
    check_history_receipt(json.loads(verified_bytes(RECEIPT107)))
    require(CACHE.stat().st_size == CACHE_BYTES and digest(CACHE) == PINS[CACHE],
            "Locked AIT cache size or SHA-256 drift")


def code_hashes():
    return {name: digest(HERE / name) for name in MODULES}


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def read_json(path):
    return json.loads(path.read_bytes())


def temp_for(path):
    return path.with_name(path.name + ".tmp")


def atomic(path, writer, *, durable=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = temp_for(path)
    with temp.open("wb") as stream:
        writer(stream)
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(temp, path)


def write_text(path, value):
    atomic(path, lambda stream: stream.write(value.encode("utf-8")))


def write_json(path, value):
    write_text(path, json_text(value))


def checkpoint(path, metadata, *, durable=True, **arrays):
    require(not path.exists() and not path.with_suffix(".sha256").exists(),
            f"Checkpoint already published: {path}")
    require(all(np.asarray(value).dtype.kind != "O" for value in arrays.values()), "Object array in checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = temp_for(path)
    with pending.open("wb") as stream:
        np.savez(stream, metadata=json_text(metadata), **arrays)
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    sha = digest(pending)
    atomic(path.with_suffix(".sha256"), lambda stream: stream.write((sha + "\n").encode("ascii")),
           durable=durable)
    os.replace(pending, path)
    return sha


def read_checkpoint(path, *, recover=False, optional=False, keys=None):
    sidecar = path.with_suffix(".sha256")
    if not path.exists() and not sidecar.exists():
        require(optional, f"Missing checkpoint: {path}")
        return None
    sha = sidecar.read_text(encoding="ascii").strip()
    require(SHA.fullmatch(sha), f"Invalid checkpoint digest: {path}")
    if not path.exists() and recover:
        pending = temp_for(path)
        require(pending.is_file() and digest(pending) == sha, f"Corrupt pending checkpoint: {path}")
        os.replace(pending, path)
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == sha, f"Checkpoint SHA-256 drift: {path}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            names = set(archive.files)
            require(len(names) == len(archive.files) and "metadata" in names,
                    f"Malformed checkpoint schema: {path}")
            selected = names - {"metadata"} if keys is None else set(keys)
            require(selected <= names - {"metadata"}, f"Missing checkpoint arrays: {path}")
            return json.loads(str(archive["metadata"])), {key: archive[key] for key in sorted(selected)}, sha


def recheck_checkpoint(path, sha, *, recover=False):
    """Check a previously verified checkpoint without decompressing its arrays."""
    recorded = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    require(SHA.fullmatch(recorded) and recorded == sha, f"Completed checkpoint sidecar drift: {path}")
    if recover and not path.exists():
        pending = temp_for(path)
        require(pending.is_file() and digest(pending) == sha, f"Corrupt pending checkpoint: {path}")
        os.replace(pending, path)
    require(digest(path) == sha, f"Completed checkpoint SHA-256 drift: {path}")


def cluster_path(out, scope):
    return out / "scope_clusters" / f"{scope}__clusters.npz"


def upstream_path(out, scope, seed=None, kind="G_PROBES"):
    name = f"{scope}__filters" if seed is None else f"{scope}__s{seed}__{kind}"
    return out / "upstream" / (name + ".npz")


def model_path(out, scope, seed, clf, sha):
    return out / "models" / f"{scope}__s{seed}__{clf}__{sha[:16]}.npz"


def mask_record(order, k):
    mask = sorted(order[:k])
    require(len(mask) == k, f"Too few active columns for k={k}")
    return dict(mask=mask, mask_sha256=mask_sha(mask))


def mask_array(method, k):
    return f"{method}__k{k}__mask"


def deployment(scope, role):
    if scope == "AIT_MAIN":
        return "AIT_CONFIRM" if role == "confirm" else "AIT_LTO_0"
    return scope


def publication_number(value):
    scaled = float(value) * 1e12
    if abs(scaled) < 2**48:
        integer = math.floor(scaled)
        if abs(scaled - integer - .5) <= .002:
            value = (integer + integer % 2) / 1e12
    return format(round(float(value), 12) or 0., ".12f").rstrip("0").rstrip(".")


def csv_text(rows):
    require(rows, "Empty publication table")
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: publication_number(value) if isinstance(value, (float, np.floating))
                         else value for key, value in row.items()})
    return stream.getvalue()


FORBIDDEN_PATH = re.compile(r"a2[_ -]scan|(?:^|[^a-z0-9])(?:r38|nf[-_ ]v3|unsw|hikari|aci[-_ ]iot)"
                            r"(?:[^a-z0-9]|$)", re.I)
HIST_FILE = re.compile(r"AIT_(?:MAIN|LTO_[12])(?:\.json|__filters\.(?:npz|sha256)|"
                       r"__s(?:42|1024|2025)__TLSG\.(?:npz|sha256)|"
                       r"__s(?:42|1024|2025)__(?:RF100|HGB|LR|MLP)__[0-9a-f]{16}\.(?:npz|sha256))\Z")


class PathAudit:
    def __init__(self, mode, out, fixtures=None):
        self.mode, self.out, self.fixtures = mode, out.resolve(), fixtures
        self.code = {p.resolve() for p in (TAIL, SELECTOR, SAMPLING, CODE107, RUN107)}
        self.local_code = {HERE / name for name in MODULES}
        self.libs = {Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()}
        self.denials = []
        self.real_data_opens = 0

    def permitted(self, path, writing):
        if FORBIDDEN_PATH.search(str(path)):
            return False
        if path == self.out or path.is_relative_to(self.out):
            return True
        if writing:
            return False
        if self.fixtures and path.is_relative_to(self.fixtures):
            return True
        if path in self.code or path in self.local_code:
            return True
        if self.mode == "real":
            if path in (CACHE, RECEIPT107):
                return True
            if path.parent in (HISTORY, HISTORY / "upstream", HISTORY / "models"):
                return HIST_FILE.fullmatch(path.name) is not None
        if os.name != "nt" and re.fullmatch(r"/proc/[0-9]+/status", str(path)):
            return True
        return any(path.is_relative_to(lib) for lib in self.libs) and (
            path.suffix.lower() in {".py", ".pyc", ".pyd", ".dll", ".so", ".zip", ".cfg"}
            or path.name in {"entry_points.txt", "direct_url.json"} and path.parent.name.endswith(".dist-info"))

    def check(self, given, writing=False):
        if not isinstance(given, (str, bytes, os.PathLike)):
            return
        original = os.fsdecode(given)
        path = Path(original).resolve()
        if FORBIDDEN_PATH.search(original) or not self.permitted(path, writing):
            self.denials.append(original)
            raise PermissionError(f"DEC-126 path denied: {original}")
        if not writing and (path == CACHE or path.is_relative_to(HISTORY) and path.suffix == ".npz"):
            self.real_data_opens += 1

    def install(self):
        def hook(event, args):
            if event == "open":
                flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
                self.check(args[0], bool(args[2] & flags))
            elif event == "os.rename":
                self.check(args[0], True)
                self.check(args[1], True)
            elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime",
                           "os.link", "os.symlink", "os.truncate"}:
                self.check(args[0], True)
                if event in {"os.link", "os.symlink"}:
                    self.check(args[1], True)

        sys.addaudithook(hook)
        return self


def args_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mode", choices=("synthetic", "real"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fixtures-dir", type=Path)
    return parser


def paths(mode, out, fixtures):
    out = out.resolve()
    require(out != HERE and out.is_relative_to(HERE) and not FORBIDDEN_PATH.search(str(out)),
            "Output must be a dedicated Plan 0 subdirectory")
    fixtures = fixtures.resolve() if fixtures else None
    if mode == "synthetic":
        require(fixtures is not None and fixtures != HERE and fixtures.is_relative_to(HERE)
                and not out.is_relative_to(fixtures) and not fixtures.is_relative_to(out)
                and not FORBIDDEN_PATH.search(str(fixtures)), "Invalid synthetic fixture boundary")
    else:
        require(fixtures is None, "Fixture directory is synthetic-only")
    return out, fixtures


class Source:
    def __init__(self, mode, fixtures, *, verify_real=False):
        self.mode = mode
        if mode == "synthetic":
            fixture = read_json(fixtures / "FIXTURES.json")
            require(fixture["mode"] == mode, "Invalid synthetic fixture identity")
            self.cache = fixtures / "synthetic_ait_102f.npz"
            self.history = fixtures / "dec107"
            self.cache_sha = fixture["cache_sha256"]
            require(digest(self.cache) == self.cache_sha, "Synthetic cache SHA-256 drift")
        else:
            self.cache, self.history, self.cache_sha = CACHE, HISTORY, PINS[CACHE]
            if verify_real:
                check_real_pins()

    def labels(self):
        with np.load(self.cache, allow_pickle=False) as archive:
            required = {"X_f32", "y", "bed_id", "subtype_id", "feature_names",
                        "testbed_names", "subtype_names", "role_id_main"}
            require(len(archive.files) == len(required) and set(archive.files) == required, "AIT schema drift")
            raw = {key: archive[key] for key in required - {"X_f32"}}
        y, bed, subtype, role = (raw[key] for key in ("y", "bed_id", "subtype_id", "role_id_main"))
        require(y.ndim == 1 and all(a.shape == y.shape for a in (bed, subtype, role))
                and all(a.dtype.kind in "bui" for a in (y, bed, subtype, role))
                and set(np.unique(y)) == {0, 1} and set(np.unique(bed)) == set(range(len(BEDS)))
                and raw["feature_names"].shape == (WIDTH,) and raw["testbed_names"].tolist() == list(BEDS)
                and raw["subtype_names"].shape == (39,)
                and ((subtype[y == 1] >= 0) & (subtype[y == 1] < 39)).all(), "AIT label or dictionary drift")
        main_roles = [np.unique(role[bed == i]) for i in range(len(BEDS))]
        codes = [{int(main_roles[i].item()) for i in beds} for beds in ROLES["AIT_MAIN"].values()]
        require(all(len(code) == 1 for code in codes) and len(set.union(*codes)) == 3, "AIT main role drift")
        if self.mode == "real":
            require(len(y) == 1_919_875, "AIT cache row count drift")
        return raw

    def info(self, scope, raw):
        roles = {part: np.flatnonzero(np.isin(raw["bed_id"], beds)) for part, beds in ROLES[scope].items()}
        info = {part: dict(y=raw["y"][rows], group=raw["bed_id"][rows],
                           subtype=raw["subtype_id"][rows], row=rows) for part, rows in roles.items()}
        require(all(set(np.unique(labels["y"])) == {0, 1} for labels in info.values()),
                f"{scope} lost binary support")
        if self.mode == "real":
            require(tuple(len(rows) for rows in roles.values()) == COUNTS[scope], f"{scope} row count drift")
        return info

    def matrices(self, info, n_rows, mask, roles):
        """Stream the row-major NPY member and materialize only the requested columns."""
        with zipfile.ZipFile(self.cache) as archive, archive.open("X_f32.npy") as stream:
            require(np.lib.format.read_magic(stream) == (1, 0), "Unexpected AIT feature header version")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            require(shape == (n_rows, WIDTH) and not fortran and dtype == np.dtype("<f4"),
                    "Unexpected AIT feature shape or layout")
            columns = np.asarray(mask, dtype=np.intp)
            rows = {part: info[part]["row"] for part in roles}
            result = {part: np.empty((len(indices), len(mask)), dtype=dtype) for part, indices in rows.items()}
            offset = stream.tell()
            row_bytes = WIDTH * dtype.itemsize
            block_rows = (4 * 1024**2) // row_bytes
            bounds = np.arange(0, n_rows + block_rows, block_rows)
            positions = {part: np.searchsorted(indices, bounds) for part, indices in rows.items()}
            for i, base in enumerate(bounds[:-1]):
                active = [(part, span[i], span[i + 1]) for part, span in positions.items() if span[i] != span[i + 1]]
                if not active:
                    continue
                stream.seek(offset + int(base) * row_bytes)
                count = min(block_rows, n_rows - int(base))
                block = stream.read(count * row_bytes)
                require(len(block) == count * row_bytes, "Truncated AIT feature member")
                values = np.frombuffer(block, dtype=dtype).reshape(count, WIDTH)
                for part, left, right in active:
                    result[part][left:right] = values[(rows[part][left:right] - base)[:, None], columns]
        impute(result)
        return result

    def manifest(self, scope, info, subtypes):
        path = self.history / f"{scope}.json"
        raw = path.read_bytes()
        record = json.loads(raw)
        wanted = {slot_key(seed, clf, method, k) for seed in SEEDS for clf in CLFS for method, k in history_arms()}
        require(record["scope"] == scope and record["mode"] == self.mode and record["jobs"] == 2
                and record["subtypes"] == subtypes and record["fit_rows"] == len(info["fit"]["y"])
                and record["label_hashes"] == label_hashes(scope, info) and wanted <= record["models"].keys(),
                f"DEC-107 scope manifest drift: {scope}")
        return record, hashlib.sha256(raw).hexdigest()


def impute(matrices):
    fit = matrices["fit"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        medians = np.asarray([np.nanmedian(col) for col in fit.T], dtype=np.float32)
    medians[np.isnan(medians)] = 0.0
    for matrix in matrices.values():
        for col, median in zip(matrix.T, medians, strict=True):
            col[np.isnan(col)] = median
        require(np.isfinite(matrix).all(), "Nonfinite AIT feature after FIT median imputation")


def label_hashes(scope, info):
    return {part: {key: hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()
                   for key, value in info[part].items()} for part in targets(scope)}


def validate_predictions(arrays, scope, info, *, own=False):
    require(set(arrays) == set(targets(scope)), f"{scope} prediction target drift")
    for part, values in arrays.items():
        allowed = (np.float64,) if own else (np.float32, np.float64)
        require(values.dtype in allowed and values.shape == info[part]["y"].shape
                and np.isfinite(values).all() and np.all((values >= 0.) & (values <= 1.)),
                f"{scope}/{part} invalid prediction probabilities")


def read_model(path, scope, seed, clf, mask, info, cfg, mode, *, own=False, recover=False, optional=False):
    item = read_checkpoint(path, recover=recover, optional=optional)
    if item is None:
        return None
    meta, arrays, sha = item
    require((meta["scope"], meta["seed"], meta["clf"], meta["mask_sha256"], meta["config"], meta["mode"])
            == (scope, seed, clf, mask_sha(mask), cfg, mode)
            and meta["fit_rows"] == len(info["fit"]["y"]) and np.array_equal(arrays.pop("mask"), mask)
            and all(math.isfinite(meta[key]) and meta[key] >= 0 for key in ("fit_wall_s", "predict_wall_s")),
            f"Canonical checkpoint binding drift: {path}")
    if own:
        require_g_full(meta["method"])
        require(meta["origin"] == "new" and meta["label_hashes"] == label_hashes(scope, info),
                f"Plan 0 checkpoint provenance drift: {path}")
    elif "label_hashes" in meta:
        require(meta["label_hashes"] == label_hashes(scope, info), f"Historical model label drift: {path}")
    validate_predictions(arrays, scope, info, own=own)
    return meta, arrays, sha


def eligible_history(manifest, seed, clf, mask):
    prefix = f"{seed}:{clf}:"
    sha = mask_sha(mask)
    for key, record in manifest["models"].items():
        if (key.startswith(prefix) and not key[len(prefix):].startswith(FORBIDDEN_ARM + "__")
                and not record.get("canonical_arm", "").startswith(FORBIDDEN_ARM + "__")
                and record["mask_sha256"] == sha and record["mask"] == mask):
            return record
    return None


@contextmanager
def file_lock(path, wait=True):
    with path.open("a+b", buffering=0) as handle:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if not wait:
                        raise RuntimeError(f"Active Plan 0 lock: {path}") from None
                    time.sleep(.01)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def deadline_check(deadline):
    require(time.perf_counter() < deadline, "Plan 0 wall-clock deadline exceeded")


def check_caps(upstream, downstream, total):
    for key, count in (("upstream", upstream), ("downstream", downstream), ("total", total)):
        require(0 <= count <= CAPS[key], f"Physical fit cap exceeded: {key} {count} > {CAPS[key]}")
    require(total == upstream + downstream, "Fit counts disagree")


def ledger_rows(out):
    path = out / LEDGER
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []


def ledger_state(rows):
    starts, ends = {}, {}
    count = dict.fromkeys(CAPS, 0)
    for row in rows:
        attempt = row["attempt"]
        if row["event"] == "reserve":
            require(attempt == len(starts) + 1 and row["kind"] in ("upstream", "downstream", "preprocess"),
                    "Malformed fit reservation")
            if row["kind"] in CAPS:
                count[row["kind"]] += 1
                count["total"] += 1
                check_caps(**count)
            starts[attempt] = row
        else:
            require(row["event"] == "finish" and attempt in starts and attempt not in ends
                    and row["status"] in ("ok", "error", "interrupted"), "Malformed fit termination")
            require(row["status"] == "ok" or bool(row.get("reason")), "Missing failed fit audit")
            ends[attempt] = row
    return starts, ends, count


def write_ledger(out, rows):
    write_text(out / LEDGER, "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))


def close_interrupted(out, reason):
    with file_lock(out / "ledger.lock"):
        rows = ledger_rows(out)
        starts, ends, _ = ledger_state(rows)
        missing = starts.keys() - ends.keys()
        if missing:
            rows.extend(dict(event="finish", attempt=attempt, status="interrupted", reason=reason)
                        for attempt in sorted(missing))
            write_ledger(out, rows)


def recorded_fit(out, deadline, record, fit):
    with file_lock(out / "ledger.lock"):
        rows = ledger_rows(out)
        starts, _, count = ledger_state(rows)
        kind = record["kind"]
        if kind in CAPS:
            count[kind] += 1
            count["total"] += 1
            check_caps(**count)
        deadline_check(deadline)
        attempt = len(starts) + 1
        write_ledger(out, [*rows, record | dict(event="reserve", attempt=attempt)])
    started, cpu = time.perf_counter(), time.process_time()
    finish = dict(event="finish", attempt=attempt)
    try:
        deadline_check(deadline)
        fit()
    except BaseException as error:
        finish.update(status="error", reason=f"{type(error).__name__}: {error}")
        raise
    else:
        finish["status"] = "ok"
    finally:
        finish.update(wall_s=time.perf_counter() - started, cpu_s=time.process_time() - cpu)
        with file_lock(out / "ledger.lock"):
            write_ledger(out, [*ledger_rows(out), finish])
    deadline_check(deadline)
    return finish

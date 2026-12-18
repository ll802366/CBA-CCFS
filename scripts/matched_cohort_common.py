"""Shared isolation contracts, checkpoint handling, and score replay for matched-cohort studies."""
import sys
sys.dont_write_bytecode = True

import argparse
import ast
from contextlib import contextmanager
import csv
import ctypes as ct
from functools import cache
import hashlib
from importlib import import_module, metadata
from itertools import product
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import stat
import time
from types import SimpleNamespace
import uuid
import warnings

THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                         "BLIS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"), "1")
os.environ.update(THREADS)

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
ROOT = EX.parent
PYTHON = ROOT / ".venv_bench_py312/Scripts/python.exe"
GIB = 1024**3
R38 = ("R38_F0", "R38_F1", "R38_F2", "R38_T2")
AIT = ("AIT_LTO_1", "AIT_LTO_2")
DOMAINS = R38 + AIT
SEEDS = (42, 1024, 2025)
UNITS = tuple(product(DOMAINS, SEEDS))
G, SHAP, EQ, ORIG = "G_Full", "RF_XGB_SHAP15", "G_Full_EqCohort", "G_Full_orig"
METHODS = (G, SHAP)
CLFS = ("RF100", "HGB", "LR500", "MLP200")
LR = "LR500"
FIT_ROWS = dict(zip(DOMAINS, (59907, 218869, 220444, 249610, 927833, 904265), strict=True))
EVAL_ROWS = dict(zip(DOMAINS, (189703, 30741, 29166, 45657, 541002, 564570), strict=True))
ATTACK_GROUPS = dict(zip(R38, ({35054, 95546, 35050, 158524}, {35051, 35050, 158524},
                              {35051, 35054, 95546}, {35051, 35054, 95546, 35050, 158524}), strict=True))
TRAIN_BEDS = dict(zip(AIT, ({0, 3, 4, 6}, {0, 2, 3, 7}), strict=True))
PPM = (2000, 5000, 10000)
FIXED = "fixed_0p5"
R38_POINTS = (FIXED,) + tuple(f"cal_cl_{rule}@{ppm}ppm" for rule, ppm in product(("emp", "tol95"), PPM))
METRICS = ("Acc", "Prec", "Rec", "F1", "Macro_F1", "MCC", "FPR", "FNR", "pure_cFPR",
           "pure_ben_row_fpr", "mixed_ben_fpr", "WCR", "WCR_ge10", "WCR_ge20", "Macro_Subtype_Recall",
           "ROC_AUC", "PR_AUC", *(f"{kind}_pAUC_{ppm}ppm" for kind, ppm in product(("flow", "cMax"), PPM)),
           "dual_1pct_reachable_pct", "wheeler_dirb_scan_recall")
TABLES = {
    1: ("LR_ALL_360", "LR_4ARM_DECOMPOSITION", "4CLF_PROTOCOL_SENSITIVITY", "EFFICIENCY_AND_LOG1P_AUDIT"),
    2: ("3WAY_ALL_LONG", "3WAY_PAIRED_DELTAS", "DOMAIN_AND_WORST_SUMMARY",
        "CLF_SEED_STABILITY_AND_MASK_OVERLAP", "GROUP_AND_SUBTYPE_BREAKDOWN", "SAMPLE_AND_COMPUTE_COST_AUDIT"),
}
SOURCES = ("dec150_common.py", "run_dec150_phase1_lr_log1p.py", "verify_dec150_phase1_independent.py",
           "dec150_eqcohort_selector.py", "run_dec150_phase2_eqcohort.py",
           "verify_dec150_phase2_independent.py", "selftest_dec150.py")
VERIFY = {1: SOURCES[2], 2: SOURCES[5]}
STAGE0 = "STAGE0_DEC150_SELFTEST_RECEIPT.json"

DEC145 = EX / "SA_AHFS_dec145_ui221_final_complete_matrix_20261216"
DEC146 = EX / "SA_AHFS_dec146_ui224_gtrirep_signedlog1p_2x2_20261216"
DEC149 = EX / "SA_AHFS_dec149_ui236_shap_primary_benchmark_6dom_20261216"
DEC119 = EX / "SA_AHFS_dec119_r38_mechanism_compass_20261212"
UI225 = DEC145 / "UI225_D_\u5148\u8fdb\u57fa\u51c6\u771f\u5b9e\u590d\u73b0"
UI227 = DEC145 / "UI227_D_\u5148\u8fdb\u57fa\u51c6\u6269\u5c55"
UI228 = DEC145 / "UI228_D_\u516c\u5e73\u6027\u8865\u8bc1"
HISTORY = tuple(sorted({
    *(p for p in EX.iterdir() if p.is_dir() and
      re.match(r"SA_AHFS_dec(?:102|103|107|115|126|137|140|144|145|146|147|148|149)_", p.name)),
    UI225, UI227, UI228, DEC119,
    *(p for p in EX.iterdir() if p.is_dir() and re.match(r"SA_AHFS_dec(?:124|127)_", p.name)),
}))
RAW_R38 = ROOT.parent / ("Dot\u79d1\u7814\u6210\u679c\u6c47\u603b/"
                         "SA-AHFS_R38_\u81ea\u4e3b\u771f\u5b9e\u6570\u636e\u96c6\u5efa\u8bbe_20261206/data")
RAW_AIT = EX / "SA_AHFS_dec107_paper1_formal_experiments_20261210/stage1_ait_clean_out/ait_clean_cache"
RAW = (RAW_R38, RAW_AIT, ROOT / "data")
SEALED = re.compile(r"(^|[_. -])(?:test|inner|sealed|confirm)(?=$|[_. -])|\u5c01\u5b58", re.I)
HIST_TABLE = "DEC149_TABLE1_FULL_720_LONG.csv"
DEC149_PINS = {
    HIST_TABLE: "ccc6b37a24a7bd6dd0fe801bf494eff7c329ed17b790c1b4c70f0477a9130373",
    "prediction_lock.json": "31ab9277fbaaaf3ae8c9855ec4276f7bd4804050362a07e45705c9db2dcc794f",
    "DEC149_INDEPENDENT_VERIFICATION.json": "1e21a8e065a9322444c8e9b8387192934ec70e280679563dc167b03267950f89",
}
CODE149 = {
    "dec149_contract": "f9b214597dbbe181d3ed4cde8e0640aea35e202f676bac0f38f3bc5868a0d479",
    "dec149_adapters": "e9baddb6910b5c4a3ddfa1f3ff6c758e77c3d861d3c89d3e3eccd6778454f1f1",
    "verify_dec149_independent": "ad83668a159c32e1e6d7f5e5e6b66a2413757abe5abcdea9a8b5d72b7dcbff04",
}
LOG_SOURCE = DEC146 / "dec146_contract.py"
LOG_SHA = "dcc41559971aee626386e1e6047b371074bdf184e91f3c5780e87b9078cce93c"
COHORT_SHA = dict(zip(UNITS, (
    "09aee6efb3cedd84744269563f24b8db9736bfb96bd8b133f8fe0e37cf3600e9",
    "08225ad130b6ee9ddb2d0e7153541ee022d1d02f08b786d8e9031b2a44953fe2",
    "23923704f45dc5e95314c16b15d0c464c530cfda065646ad839074e996fce2ab",
    "7bd38a6e4fd8587ffbea562c960739ac9cc4f22ffb1a8f5e66301a379ec4c969",
    "ea86dea0ab6db6cfbf794cf303eccbff3c65f6124438018df11850b899c4157c",
    "9a343ff4b9da7b60401431ac2c45fd9c11b9f92232815da9e3174e2c84fbabfd",
    "b5275d88c86acb9e50bd71770674f9d266f34a01966b0dd2378d7168a6124dab",
    "57a2a8cb015ecce78f93b9de5c5c51bad251d95d87fbe782fe2d33a877f9b128",
    "c5baebab6a7611adbaa1fcc80a84999c122d50ec725702acb4b454495acb9fcc",
    "d20fc93149de248fa5743f4dc35d2e33de0e350478e045a2aee77269fd1d2059",
    "138ed441a668617904fcd8dbe043614eb04c5b9ece136d71d6b2d1b78bc01b09",
    "c1f3d5447255fcc4fdaf6aadc9bbf564a5fe26cc2eca78d3b9af41114b7602c1",
    "ee9448446e458197981a95b93584fe5dd70996ea5ddb83168cb2e3e041959d3b",
    "0951abb63bd4be23209b09e877015ec9b3c7c623f81ed16822b0439f03cd15a4",
    "c4289fc4aae1690371403d1c95abd7553c3bfa3ccb4960b8839b7dca12622310",
    "ddf962a2245f2454ee3ca3bec85b07a6076705cdb6e475d4673a0f23386ff42c",
    "264eda91bf7be85d8f75e05ad7043fb41b04e77f2425648ef52fd710413b4d24",
    "a69541b1b672daa94816657f312e0047d044161bda58300699a3f2ec7a243d36",
), strict=True))
REUSE_LR = {
    ("R38_F0", 42): ("2055293b2f48220a18ce6650c5f2050397fff8ab1875de7940536f8e61e68b70",
                     "318acf65d42d4739c77828f5a5a9dfffcf29c6d728da67c65c078707d093a4be", 55),
    ("R38_F0", 2025): ("ff70ab902153df0c9266291f7ef5e71180884f281cfe1404bb411cda9aef4c37",
                       "df6b15819632c99c7d62cb8514a92a256fedcbc790e0bd05132cc5d683866b73", 49),
    ("R38_F2", 42): ("acb729ab8f161b63f2d539d936f799b01fe9ba2963298077b78b3fc6b28d2057",
                     "6e81d90d76a3f0a07479d6c249cbc368f09d96e41d799920790a4092d31d88df", 24),
    ("R38_F2", 2025): ("8a4a038969957440b01e5f9e89eb3089a0474da25324b0188aed8e50054fbc5e",
                       "ed4ad74d67b510c6dc6faf52663ba414b69881faf0e2309bc790c40a18fb0145", 29),
}
REUSE_EQ = {
    ("R38_F2", 42): ("d5f1db8e3d67117b2d5a02131068677529c4a19857fa8d2a5dba7e574d0058ea",
                     "3cbcffffd1bc563986a0aae8a5286e33b7eef4451875779f7c1947f1e21f3845"),
    ("AIT_LTO_2", 42): ("e557fed855e790e88dde570a5db98b61a447f6d3cdbc2f398c3cf45ef2ea8621",
                        "189088fd19be3328e2af83e5afd450e1b5a04421e0b48791bb0b2df648d5b2bd"),
}
UI228_RECEIPT = "9c4e58be8c80a9f0db5f8d7ddac90772155ee04dd730346a3c5e593e82833929"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment(verifier=False):
    require(sys.version_info[:3] == (3, 12, 0) and Path(sys.executable).resolve() == PYTHON.resolve()
            and sys.flags.dont_write_bytecode, f"Use {PYTHON} -B")
    pins = {"numpy": "2.4.4", "scipy": "1.17.1"}
    if not verifier:
        pins["scikit-learn"] = "1.9.0"
    actual = {key: metadata.version(key) for key in pins}
    require(actual == pins, f"Environment drift: {actual}")
    return actual


def unit_id(domain, seed):
    return f"{domain}__s{seed}"


def model_id(domain, seed, method, clf):
    return f"{unit_id(domain, seed)}__{method}__{clf}"


def points(domain):
    return R38_POINTS if domain in R38 else (FIXED,)


def table_names(phase):
    return tuple(f"PHASE{phase}_TABLE{i}_{name}.csv" for i, name in enumerate(TABLES[phase], 1))


def receipt_name(phase, kind):
    return f"PHASE{phase}_{kind}.json"


def sources():
    return {name: sha(HERE / name) for name in SOURCES}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(values, dtype=None):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def check(path, pin):
    require(re.fullmatch("[0-9a-f]{64}", pin) and sha(path) == pin, f"SHA-256 mismatch: {path}")
    return Path(path)


def encode(obj):
    def convert(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, default=convert) + "\n").encode()


def normalized(obj):
    return json.loads(encode(obj))


def read_json(path, pin=None):
    path = check(path, pin) if pin is not None else Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def secure_path(path, root):
    path = Path(os.path.abspath(path))
    require(path.is_relative_to(root) and path.resolve() == path, f"Aliased or out-of-scope path: {path}")
    for part in (*path.relative_to(root).parts, root.name):
        require(not SEALED.search(part) and ":" not in part and not part.endswith((".", " ")),
                f"Sealed or ambiguous path: {path}")
    probe = path
    while probe != root.parent:
        if probe.exists():
            info = probe.lstat()
            require(not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    and (not probe.is_file() or info.st_nlink == 1), f"Linked path: {probe}")
        probe = probe.parent
    return path


@contextmanager
def atomic(path, text=False):
    path = secure_path(path, HERE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x" if text else "xb", **({"encoding": "utf-8", "newline": ""} if text else {})) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as stream:
        stream.write(encode(obj))


def write_npz(path, **arrays):
    with atomic(path) as stream:
        np.savez(stream, **arrays)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path, text=True) as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_npz(path, pin=None):
    path = check(path, pin) if pin is not None else Path(path)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def hygiene():
    counts = dict.fromkeys(("bom", "u00b7", "u2022", "pyc", "pycache"), 0)
    for directory, dirs, files in os.walk(HERE, followlinks=False):
        counts["pycache"] += sum(name.lower() == "__pycache__" for name in dirs)
        for name in files:
            path = secure_path(Path(directory) / name, HERE)
            counts["pyc"] += path.suffix.lower() == ".pyc"
            if path.suffix.lower() in {".py", ".md", ".json", ".csv", ".jsonl", ".log", ".txt"}:
                raw = path.read_bytes()
                raw.decode("utf-8")
                counts["bom"] += raw.count(bytes.fromhex("efbbbf"))
                counts["u00b7"] += raw.count(chr(183).encode())
                counts["u2022"] += raw.count(chr(8226).encode())
    return counts


def snapshot():
    """Fingerprint file metadata without opening any historical file or sealed pool."""
    require(len(HISTORY) >= 17, "Incomplete set of protected roots")
    result = {}
    visited = set()
    extended = chr(92)*2 + "?" + chr(92)
    for root in sorted(HISTORY, key=lambda p: (-len(p.parts), str(p))):
        require(root.is_dir() and root.resolve() == root, f"Missing/aliased historical root: {root}")
        long_root = Path(extended + str(root))
        root_info = long_root.lstat()
        entries = [(".", root_info.st_mode, root_info.st_size, root_info.st_mtime_ns,
                    root_info.st_file_attributes, root_info.st_ino)]
        pending = [long_root]
        while pending:
            directory = pending.pop()
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda item: item.name)
            for child in children:
                p = Path(child.path)
                info = child.stat(follow_symlinks=False)
                entries.append((p.relative_to(long_root).as_posix(), info.st_mode, info.st_size,
                                info.st_mtime_ns, info.st_file_attributes))
                if stat.S_ISDIR(info.st_mode) and p not in visited and not (
                        info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    pending.append(p)
        visited.add(long_root)
        result[str(root)] = hashlib.sha256(encode(entries)).hexdigest()
    return result


class AccessAudit:
    """Audit ordinary Python file opens and deny writes into protected history."""
    def __init__(self, mode):
        self.mode = mode
        self.real_data_opens = self.blocked_opens = 0
        self.role = "fit"
        sys.addaudithook(self.check)

    def record(self):
        return dict(real_data_opens=self.real_data_opens, blocked_opens=self.blocked_opens,
                    confirm_rows_loaded=0, sealed_opens=0)

    def check(self, event, args):
        if event == "open":
            path, _, flags = args
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            self.path(path, writing)
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime", "os.truncate"):
            self.path(args[0], True)
        elif event in ("os.rename", "os.link", "os.symlink"):
            for value in args[:2]:
                self.path(value, True)

    def path(self, value, writing):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return
        path = Path(os.path.abspath(os.fsdecode(value)))
        # Inspect both names so a junction outside the registered roots cannot mask an input.
        resolved = path.resolve()
        names = (path, resolved)
        raw = next((root for root in RAW if any(p.is_relative_to(root) for p in names)), None)
        history = any(p.is_relative_to(root) for p in names for root in HISTORY)
        local = any(p.is_relative_to(HERE) for p in names)
        try:
            if raw or history or local:
                require(path == resolved, f"File alias denied: {path}")
            if raw:
                secure_path(path, raw)
                require(not writing and self.mode == "real", f"Real data denied: {path}")
                if raw == RAW_R38:
                    valid = {"FIT_META.npz", "FIT_X.npz"}
                    if self.role == "predict":
                        valid |= {"CAL_META.npz", "CAL_X.npz", "DEV_META.npz", "DEV_X.npz"}
                    elif self.role == "score":
                        valid = {"FIT_META.npz", "CAL_META.npz", "DEV_META.npz"}
                    require(path.parent == raw and path.name in valid, f"Unregistered R38 role: {path}")
                else:
                    require(raw == RAW_AIT and path.parent == raw and path.name in
                            ("ait_clean_102f.npz", "AIT_CLEAN_CACHE_MANIFEST.json"), f"Unregistered raw path: {path}")
                self.real_data_opens += 1
            elif history:
                require(not writing, f"Protected history write denied: {path}")
                if self.mode == "synthetic":
                    require(path.suffix.lower() in (".py", ".pyc") or path.name == "__pycache__",
                            f"Historical payload denied in Stage 0: {path}")
                require(not any(SEALED.search(p) for p in path.relative_to(EX).parts),
                        f"Sealed historical object denied: {path}")
            elif local:
                require(not any(SEALED.search(p) for p in path.relative_to(HERE).parts), f"Sealed path: {path}")
        except ValueError as error:
            self.blocked_opens += 1
            raise PermissionError(str(error)) from error


def extract(path, pin, names, **scope):
    tree = ast.parse(check(path, pin).read_bytes().decode("utf-8-sig"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in nodes} == set(names), f"Frozen functions missing from {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


@cache
def legacy():
    for name, pin in CODE149.items():
        check(DEC149 / (name + ".py"), pin)
    sys.path.append(str(DEC149))
    modules = {name: import_module(name) for name in CODE149}
    for name, module in modules.items():
        require(Path(module.__file__).resolve() == DEC149 / (name + ".py"), f"Shadowed module: {name}")
    os.environ.update(THREADS)
    return SimpleNamespace(contract=modules["dec149_contract"], adapters=modules["dec149_adapters"],
                           reference=modules["verify_dec149_independent"])


@cache
def frozen_log():
    return extract(LOG_SOURCE, LOG_SHA, ("fit_signed_log1p", "transform_signed_log1p", "scaler_reference"),
                   np=np, require=require)


def fit_signed_log1p(x):
    return frozen_log().fit_signed_log1p(x)


def transform_signed_log1p(x, params):
    return frozen_log().transform_signed_log1p(x, params)


def scaler_reference(x):
    return frozen_log().scaler_reference(x)


def no_sklearn():
    require(not any(k == "sklearn" or k.startswith("sklearn.") for k in sys.modules), "sklearn is loaded")


def lr_config(seed):
    return dict(C=1.0, max_iter=500, solver="lbfgs", random_state=seed)


def mask_check(mask, width):
    require(len(mask) == 15 and all(type(x) is int for x in mask) and
            mask == sorted(set(mask)) and 0 <= mask[0] <= mask[-1] < width, f"Invalid ordered mask {mask}")


def cohort_offsets(y, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        size = min(6000, len(rows))
        selected.append(rows if size == len(rows) else rng.choice(rows, size, replace=False))
    return np.sort(np.concatenate(selected)).astype("<i8", copy=False)


@cache
def synthetic(domain):
    """Deterministic, disjoint legal roles, with a deliberate selector support edge."""
    rng = np.random.default_rng(150 + DOMAINS.index(domain))
    n = 240
    y = (np.arange(n) % 2).astype(np.int8)
    row = np.arange(n)
    positive_groups = np.array(sorted(ATTACK_GROUPS[domain] if domain in R38 else TRAIN_BEDS[domain]))
    groups = positive_groups[(row // 2) % len(positive_groups)]
    if domain in R38:
        groups = np.where(y == 1, groups, 10000 + row // 8)
    x = rng.normal(size=(n, 30)) + y[:, None] * np.linspace(1.2, 0.1, 30)
    x[:, 0] = np.exp(2.5 * x[:, 0])
    x[:, 1] = np.where(row % 13 == 0, 1.0 + abs(x[:, 1])**3, 0.0)
    x[:, 26] = x[:, 4]
    x[:, 27] = -x[:, 4]
    x[:, 29] = 1
    x[::33, 6] = np.nan
    x[::24, 9] = np.nan
    names = [f"synthetic_{j:02d}" for j in range(x.shape[1])]
    ev_n = 152
    ey = (np.arange(ev_n) % 2).astype(np.int8)
    ev = rng.normal(size=(ev_n, 30)) + ey[:, None] * np.linspace(1.2, 0.1, 30)
    ev[:, 0] = np.exp(2.5 * ev[:, 0])
    ev[::11, 6] = np.nan
    ev_rows = np.arange(ev_n) + 2000
    if domain in R38:
        group = np.where(ey, 300 + (ev_rows // 2) % 4, 400 + ev_rows // 8)
        labels = dict(y=ey, pure_benign=ey == 0, closure_id=group, row_id=ev_rows)
        cal = rng.normal(size=(360, 30))
        cal[:, 0] = np.exp(2.5 * cal[:, 0])
        cal_labels = dict(y=np.zeros(360, dtype=np.int8), closure_id=np.arange(360),
                          pure_benign=np.ones(360, dtype=bool), row_id=np.arange(360) + 5000)
    else:
        x, ev = x.astype("f4"), ev.astype("f4")
        hold = sorted({0, 2, 3, 4, 6, 7} - TRAIN_BEDS[domain])
        labels = dict(y=ey, subtype=np.resize([1, 21, 1, 21, 1, 2, 1, 3], ev_n),
                      group=np.asarray(hold)[ev_rows // 2 % len(hold)], row=ev_rows)
        cal = cal_labels = None
    return SimpleNamespace(fit=x, y=y, groups=groups, row=row + 10000 * DOMAINS.index(domain),
                           names=names, eval=ev, cal=cal, labels=dict(eval=labels, cal=cal_labels))


def expected_cohort(mode, domain, seed):
    return COHORT_SHA[domain, seed] if mode == "real" else array_sha(
        cohort_offsets(synthetic(domain).y, seed), "<i8")


def impute(domain, x, med=None):
    a = legacy().adapters
    return a.r38().impute(x, med) if domain in R38 else a.ait_impute(x, med)


@cache
def fit_identity(out, mode, domain):
    if mode == "synthetic":
        data = synthetic(domain)
        return data.y, data.groups, data.row
    a = legacy().adapters
    if domain in R38:
        rows, _, meta = a.r38_indices(out, mode, domain)
        return (a.r38_y(out, mode, rows, len(meta["row_id"])), meta["closure_id"][rows],
                meta["row_id"][rows])
    with a.ait_source(out, mode) as (archive, stream, beds, _):
        rows = a.ait_rows(beds, domain, "fit", mode)
        return a.ait_member(archive, stream, "y", beds, rows), beds[rows], rows


def raw_cohort(out, mode, domain, seed):
    """Materialize only cohort feature rows, after verifying their frozen identity."""
    y, groups, ids = fit_identity(out, mode, domain)
    offsets = cohort_offsets(y, seed)
    require(array_sha(offsets, "<i8") == expected_cohort(mode, domain, seed),
            f"Locked SHAP offsets mismatch: {domain}/{seed}")
    if mode == "synthetic":
        data = synthetic(domain)
        x, names = data.fit[offsets].copy(), data.names
    else:
        a = legacy().adapters
        if domain in R38:
            rows, _, meta = a.r38_indices(out, mode, domain)
            names = a.r38_names(out, mode, "FIT")
            x = a.r38_x(out, mode, "FIT", rows[offsets], list(range(len(names))), len(meta["row_id"]))
        else:
            with a.ait_source(out, mode) as (archive, stream, beds, names):
                rows = a.ait_rows(beds, domain, "fit", mode)
                x = a.ait_member(archive, stream, "X_f32", beds, rows[offsets],
                                 columns=np.arange(len(names)))
    g = groups[offsets].copy()
    if mode == "synthetic" and (domain, seed) == ("R38_F1", 1024):
        loc = (y[offsets] == 1) & (g == min(ATTACK_GROUPS[domain]))
        g[loc] = max(ATTACK_GROUPS[domain])
    return x, y[offsets], g, offsets, names, ids[offsets]


def fit_data(out, mode, domain, mask):
    if mode == "real":
        return legacy().adapters.fit_data(out, mode, domain, mask)
    data = synthetic(domain)
    x = np.ascontiguousarray(data.fit[:, mask])
    med = impute(domain, x)
    return x, data.y, data.names, med


def predict_data(out, mode, domain, mask, med, names):
    if mode == "real":
        return legacy().adapters.predict_data(out, mode, domain, mask, med, names)
    data = synthetic(domain)
    ev = data.eval[:, mask].copy()
    cal = data.cal[:, mask].copy() if data.cal is not None else None
    for x in (ev, cal):
        if x is not None:
            impute(domain, x, med)
    return cal, ev


@cache
def labels_for(out, mode, domain):
    return (synthetic(domain).labels if mode == "synthetic" else
            legacy().adapters.labels_for(out, mode, domain))


def record(domain, seed, method, clf, mask, path, **extra):
    return dict(domain=domain, seed=seed, method=method, clf=clf, mask=mask, path=str(path),
                file_sha256=sha(path), eval_key="eval", fit_variant=clf, **extra)


def frozen_catalog(out, mode, *, verify_files=False):
    if mode == "real":
        root = DEC149 / "real_out"
        lock = read_json(root / "prediction_lock.json", DEC149_PINS["prediction_lock.json"])
        verify = read_json(root / "DEC149_INDEPENDENT_VERIFICATION.json",
                           DEC149_PINS["DEC149_INDEPENDENT_VERIFICATION.json"])
        require(lock["mode"] == "real" and verify["status"] == "PASS" and not verify["sklearn_loaded"]
                and verify["prediction_lock_sha256"] == DEC149_PINS["prediction_lock.json"],
                "DEC-149 verification or prediction index drift")
        records = list(lock["models"].values())
    else:
        records = read_json(out / "_fixtures/catalog.json")
    result = {}
    masks = {}
    for rec in records:
        d, s, m, f = (rec[k] for k in ("domain", "seed", "method", "clf"))
        key = model_id(d, s, m, f)
        roots = HISTORY if mode == "real" else (out / "_fixtures",)
        path = Path(rec["path"])
        owner = next((root for root in roots if path.is_relative_to(root)), None)
        require(owner is not None and key not in result, f"Invalid frozen catalog identity: {key}")
        secure_path(path, owner)
        mask = rec["mask"]
        mask_check(mask, (74 if d in R38 else 102) if mode == "real" else 30)
        require(masks.setdefault((d, s, m), mask) == mask, f"Frozen mask differs by classifier: {key}")
        if verify_files:
            check(path, rec["file_sha256"])
        result[key] = rec
    require(set(result) == {model_id(d, s, m, f) for (d, s), m, f in product(UNITS, METHODS, CLFS)},
            "Incomplete frozen mask/model catalog")
    return result


def frozen_table(out, mode):
    path = (check(DEC149 / "real_out" / HIST_TABLE, DEC149_PINS[HIST_TABLE]) if mode == "real"
            else out / "_fixtures" / HIST_TABLE)
    rows = read_csv(path)
    require(len(rows) == 720, "DEC-149 Table 1 cardinality drift")
    result = {}
    strings = {"domain", "clf", "method", "operating_point", "fit_variant", "model_source", "file_sha256",
               "origin", "status", "representation"}
    for row in rows:
        converted = {}
        for k, v in row.items():
            if v == "":
                converted[k] = None
            elif k in strings:
                converted[k] = v
            elif v in ("True", "False"):
                converted[k] = v == "True"
            else:
                try:
                    converted[k] = int(v)
                except ValueError:
                    converted[k] = float(v)
        key = score_key(converted)
        require(key not in result, f"Duplicate frozen score row: {key}")
        result[key] = converted
    return result


def score_key(row):
    return tuple(row[k] for k in ("domain", "seed", "method", "clf", "operating_point"))


def predictions(rec, labels):
    path = Path(rec["path"])
    check(path, rec["file_sha256"])
    return legacy().reference.load_raw(rec, labels)


def scores_for(out, mode, rec, independent=False):
    labels = labels_for(out, mode, rec["domain"])
    ev, cal = predictions(rec, labels)
    lib = legacy()
    if independent:
        scores, detail = lib.reference.reference(rec["domain"], labels, ev, cal)
    else:
        scores = lib.adapters.score(rec["domain"], labels, ev, cal)
        key = "closure_id" if rec["domain"] in R38 else "subtype"
        detail = {op: {r["group"]: (r["attack_rows"], r["attack_hits"], r["recall"])
                       for r in lib.adapters.group_breakdown(labels["eval"], ev, value["threshold"], key)}
                  for op, value in scores.items() if rec["domain"] in AIT or op in R38_POINTS[-3:]}
    return scores, detail


def score_row(rec, op, values):
    return ({k: rec.get(k) for k in ("domain", "seed", "method", "clf", "fit_variant", "file_sha256", "n_iter",
                                    "converged", "origin", "model_source")}
            | dict(operating_point=op, k_features=15, status="PASS") | values)


class Comparison:
    def __init__(self):
        self.count = 0
        self.maximum = 0.0

    def cell(self, wanted, got, where, limit=1e-11):
        self.count += 1
        if isinstance(wanted, (int, float, np.number)) and not isinstance(wanted, (bool, np.bool_)):
            delta = abs(float(wanted) - float(got))
            require(math.isfinite(delta) and delta <= limit, f"Cell mismatch {where}: {wanted} vs {got}")
            self.maximum = max(self.maximum, delta)
        else:
            require(wanted == got, f"Cell mismatch {where}: {wanted!r} vs {got!r}")

    def rows(self, expected, path):
        got = read_csv(path)
        require(len(expected) == len(got), f"Row count mismatch: {path}")
        fields = set().union(*(r.keys() for r in expected))
        for number, (left, right) in enumerate(zip(expected, got, strict=True), 2):
            require(fields == set(right), f"Column mismatch: {path.name}")
            for k in fields:
                value = left.get(k)
                if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
                    self.cell(value, right[k], (path.name, number, k))
                else:
                    self.cell("" if value is None else str(value), right[k], (path.name, number, k))


def baseline_scores(out, mode, catalog, comparison=None):
    frozen = frozen_table(out, mode)
    rows, details = [], {}
    for key in sorted(catalog):
        rec = catalog[key]
        values, detail = scores_for(out, mode, rec, independent=comparison is not None)
        for op, metrics in values.items():
            model = score_row(rec, op, metrics)
            old = frozen[score_key(model)]
            require(old["file_sha256"] == rec["file_sha256"] and old["fit_variant"] == rec["fit_variant"],
                    f"Frozen index/Table 1 identity mismatch: {key}/{op}")
            if comparison is not None:
                for metric, value in metrics.items():
                    comparison.cell(value, old.get(metric), (key, op, metric))
            rows.append(model | {k: old[k] for k in metrics})
        details[key] = detail
    return rows, details


def add_exceedance(row):
    point = row["operating_point"]
    if row["domain"] in AIT or row.get("status") != "PASS" or "@" not in point:
        return row | dict(flow_over=None, closure_over=None, either_over=None)
    limit = int(point.split("@")[1].removesuffix("ppm")) / 1e6
    flow, closure = row["FPR"] > limit, row["pure_cFPR"] > limit
    return row | dict(flow_over=int(flow), closure_over=int(closure), either_over=int(flow or closure))


def mean(values):
    values = [value for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def fit_model(model, x, y, ticket):
    from sklearn.exceptions import ConvergenceWarning

    require(not ticket.exists(), f"Prior fit attempt without a published checkpoint: {ticket}")
    write_json(ticket, dict(status="START"))
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        model.fit(x, y)
    require(model.classes_.tolist() == [0, 1], "Binary class order drift")
    iters = getattr(model, "n_iter_", None)
    result = dict(status="COMPLETE", fit_wall_s=time.perf_counter() - started,
                  n_iter=int(np.max(iters)) if iters is not None else None,
                  warnings=[str(w.message) for w in notices],
                  converged=not any(issubclass(w.category, ConvergenceWarning) for w in notices))
    write_json(ticket, result)
    return result


def new_counts(out):
    counts = {}
    for kind in ("up", "down"):
        attempts = list(out.rglob(f"{kind}_*.attempt.json"))
        counts[kind] = len(attempts)
        counts[f"{kind}_completed"] = sum(read_json(p)["status"] == "COMPLETE" for p in attempts)
    return counts


def publish(path, value):
    if path.exists():
        require(read_json(path) == normalized(value), f"Checkpoint lock changed: {path}")
    else:
        write_json(path, value)


def validate_model(rec, out):
    p = Path(rec["path"])
    if p.is_relative_to(out):
        secure_path(p, out)
    else:
        root = next((root for root in HISTORY if p.is_relative_to(root)), None)
        require(root is not None, f"Unexpected model path: {p}")
        secure_path(p, root)
    check(p, rec["file_sha256"])


def cli(phase, verifier=False):
    parser = argparse.ArgumentParser(description=f"DEC-150 Phase {phase}")
    parser.add_argument("--mode", required=True, choices=("synthetic", "real"))
    parser.add_argument("--out", type=Path, required=True)
    if not verifier:
        parser.add_argument("--wall-limit-s", type=float, default=260 if phase == 1 else 1700)
        parser.add_argument("--_stage", choices=("fit", "score"))
        parser.add_argument("--_unit")
        if phase == 2:
            parser.add_argument("--r38-workers", type=int, default=3)
            parser.add_argument("--ait-workers", type=int, default=2)
    return parser.parse_args()


def output(path, phase, mode):
    path = secure_path(path, HERE)
    require(path != HERE, "Use a dedicated DEC-150 output directory")
    if mode == "real":
        require(path == HERE / f"phase{phase}_out", "Real phase output must use its registered directory")
        stage = read_json(HERE / STAGE0)
        require(stage["status"] == "PASS" and stage["sources_sha256"] == sources(),
                "Current scripts lack a passing Stage 0 receipt")
    else:
        require(not any(p in ("phase1_out", "phase2_out") for p in path.relative_to(HERE).parts),
                "Synthetic output cannot enter either registered real phase directory")
    for parent in path.parents:
        if parent == HERE:
            break
        require(not (parent / "identity.json").exists(), f"Cannot nest output in another run: {parent}")
    return path


@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "_run.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def identity(out, mode, phase):
    path = out / "identity.json"
    require(not (out / "_fixtures").exists() or mode == "synthetic", "Synthetic fixture in real output")
    value = dict(mode=mode, phase=phase, sources_sha256=sources())
    publish(path, value)
    return value


def verify_identity(out, mode, phase):
    expected = dict(mode=mode, phase=phase, sources_sha256=sources())
    require(read_json(out / "identity.json") == expected, "Wrong phase, mode, or source identity")


def command(script, mode, out, *options):
    return [str(PYTHON), "-B", str(HERE / script), "--mode", mode, "--out", str(out), *map(str, options)]


class Supervisor:
    """Suspended children enter a single Win32 Job before running any Python code."""
    def __init__(self, started, fit_wall, hard_wall):
        self.started, self.fit_wall, self.hard_wall = started, fit_wall, hard_wall
        self.peak_tree, self.peak_single = 0, 0
        self.paused = False

    def __enter__(self):
        self.api = legacy().contract.frozen_module("_dec145_support")
        os.environ.update(THREADS)
        self.job = self.api.Job().__enter__()
        try:
            limits = self.api.ExtendedJobLimits()
            limits.basic.flags = 0x2000 | 0x100 | 0x200
            limits.process_memory = limits.job_memory = 6 * GIB
            if not self.api.SET_JOB(self.job.handle, 9, ct.byref(limits), ct.sizeof(limits)):
                raise ct.WinError(ct.get_last_error())
        except BaseException:
            self.job.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        self.job.__exit__(*exc)

    def sample(self, *, fit=False):
        rss, single = self.job.sample()
        self.peak_tree = max(self.peak_tree, rss, single)
        self.peak_single = max(self.peak_single, single)
        self.paused = rss > 3.5 * GIB if self.paused else rss >= 4.5 * GIB
        require(self.peak_tree <= 6 * GIB, "Process-tree RSS exceeded 6 GiB")
        require(time.perf_counter() - self.started <= (self.fit_wall if fit else self.hard_wall),
                "Phase wall-clock cap exceeded")

    def pool(self, jobs, limits, *, fit):
        os.environ.update(THREADS)
        pending = list(jobs)
        running = {}
        peak = dict.fromkeys(limits, 0)
        while pending or running:
            self.sample(fit=fit)
            for child, family in list(running.items()):
                code = child.poll()
                if code is not None:
                    self.peak_single = max(self.peak_single, self.api.memory(int(child._handle))[1])
                    require(code == 0, f"Supervised {family} subprocess failed with exit code {code}")
                    del running[child]
            for family, cmd in list(pending):
                count = list(running.values()).count(family)
                if not self.paused and count < limits[family]:
                    child = self.job.start(cmd)
                    running[child] = family
                    pending.remove((family, cmd))
                    peak[family] = max(peak[family], count + 1)
                    self.sample(fit=fit)
            if pending or running:
                time.sleep(.05)
        require(not self.job.members(), "Unexpected live worker descendants")
        return peak

    def record(self):
        self.sample()
        return dict(wall_s=time.perf_counter() - self.started, peak_tree_rss=self.peak_tree,
                    peak_single_rss=self.peak_single, fit_wall_limit_s=self.fit_wall,
                    wall_hard_cap_s=self.hard_wall, job_memory_cap_bytes=6 * GIB)


def publish_tables(out, mode, phase, lock, tables, **details):
    for name, rows in zip(table_names(phase), tables, strict=True):
        write_csv(out / name, rows)
    write_json(out / receipt_name(phase, "SUMMARY"),
               dict(mode=mode, phase=phase, sklearn_loaded=False, prediction_lock_sha256=sha(lock),
                    table_rows=dict(zip(table_names(phase), map(len, tables), strict=True)),
                    table_sha256={name: sha(out / name) for name in table_names(phase)}, **details))


def verify_tables(out, mode, phase, lock, tables, comparison, **details):
    summary = read_json(out / receipt_name(phase, "SUMMARY"))
    require(summary == dict(mode=mode, phase=phase, sklearn_loaded=False, prediction_lock_sha256=sha(lock),
                            table_rows=dict(zip(table_names(phase), map(len, tables), strict=True)),
                            table_sha256={name: sha(out / name) for name in table_names(phase)}, **details),
            "Summary or published table lock mismatch")
    for name, rows in zip(table_names(phase), tables, strict=True):
        comparison.rows(rows, out / name)


def validate_receipt(out, mode, phase, lock):
    rec = read_json(out / receipt_name(phase, "RUN_RECEIPT"))
    counts = new_counts(out)
    cap_up, cap_down = (0, 36) if phase == 1 else (64, 64)
    require(rec["mode"] == mode and rec["phase"] == phase
            and rec["status"] in ("PASS", "PENDING_VERIFICATION")
            and rec["prediction_lock_sha256"] == sha(lock)
            and rec["new_upstream_fits"] == counts["up_completed"] == counts["up"] <= cap_up
            and rec["new_downstream_fits"] == counts["down_completed"] == counts["down"] <= cap_down
            and rec["sealed_opens"] == rec["confirm_rows_loaded"] == 0,
            "Run receipt or fit budget drift")
    if phase == 1:
        require(rec["non_lr_new_fits"] == 0, "Phase 1 includes non-LR fits")
    require(rec["history_before"] == snapshot(), "Protected historical directory changed")
    require(rec["peak_single_rss"] <= rec["peak_tree_rss"] <= 6 * GIB
            and rec["wall_s"] <= (300 if phase == 1 else 1800)
            and (mode != "synthetic" or rec["real_data_opens"] == rec["real_fits"] == 0),
            "Resource or synthetic access receipt drift")
    return rec


def complete_verification(out, mode, phase, audit, comparison, **details):
    no_sklearn()
    clean = hygiene()
    require(not any(clean.values()), f"Directory hygiene failure: {clean}")
    record = dict(status="PASS", mode=mode, phase=phase, sklearn_loaded=False,
                  history_unchanged=True, hygiene=0, hygiene_counts=clean, max_abs_diff=comparison.maximum,
                  numeric_and_identity_checks=comparison.count, **audit.record(), **details)
    write_json(out / receipt_name(phase, "INDEPENDENT_VERIFICATION"), record)
    print(f"PHASE {phase} INDEPENDENT VERIFICATION: PASS", flush=True)

def ensure_synthetic_history(out):
    """Build synthetic substitutes for the two frozen DEC-149 arms without fits."""
    root = out / "_fixtures"
    catalog = root / "catalog.json"
    if catalog.exists():
        return
    rows, records = [], []
    for (domain, seed), method, clf in product(UNITS, METHODS, CLFS):
        mask = list(range(15)) if method == G else list(range(3, 18))
        data = synthetic(domain)
        rng = np.random.default_rng([seed, CLFS.index(clf), METHODS.index(method)])
        coef = rng.uniform(-.3, .7, len(mask))
        path = root / (model_id(domain, seed, method, clf) + ".npz")
        cal, ev = predict_data(out, "synthetic", domain, mask, np.zeros(15), data.names)
        from scipy.special import expit
        values = dict(eval=expit(ev @ coef), mask=mask)
        if cal is not None:
            values["cal"] = expit(cal @ coef)
        write_npz(path, **values)
        rec = record(domain, seed, method, clf, mask, path, fit_rows=len(data.y),
                     origin="synthetic_frozen", model_source="synthetic_DEC149", converged=True,
                     selector_rows=len(data.y), explanation_rows=20 if method == SHAP else None,
                     fit_wall_s=.02, predict_wall_s=.001, selection_wall_s=.08)
        records.append(rec)
        metrics, _ = scores_for(out, "synthetic", rec)
        rows.extend(score_row(rec, op, cells) for op, cells in metrics.items())
    write_csv(root / HIST_TABLE, rows)
    write_json(catalog, records)


def preliminary_receipt(out, mode, phase, lock, history, resources, before, accessed, **extra):
    counts = new_counts(out)
    require(counts["up"] == counts["up_completed"] and counts["down"] == counts["down_completed"],
            "Unfinished fit ledger")
    require(snapshot() == history, "Protected historical directories changed")
    require(not any(hygiene().values()), "Phase directory hygiene failure")
    ev = dict(real_data_opens=sum(r["real_data_opens"] for r in accessed),
              confirm_rows_loaded=sum(r["confirm_rows_loaded"] for r in accessed),
              sealed_opens=sum(r["sealed_opens"] for r in accessed))
    require(not ev["confirm_rows_loaded"] and not ev["sealed_opens"]
            and (mode == "real" or not ev["real_data_opens"]), "Access isolation failure")
    write_json(out / receipt_name(phase, "RUN_RECEIPT"),
               dict(status="PENDING_VERIFICATION", mode=mode, phase=phase, history_before=history,
                    prediction_lock_sha256=sha(lock), new_upstream_fits=counts["up"],
                    new_downstream_fits=counts["down"], invocation_new_upstream_fits=counts["up"] - before["up"],
                    invocation_new_downstream_fits=counts["down"] - before["down"],
                    real_fits=counts["up"] + counts["down"] if mode == "real" else 0,
                    **ev, **resources, **extra))


def finish_receipt(out, phase, monitor):
    path = out / receipt_name(phase, "RUN_RECEIPT")
    report = out / receipt_name(phase, "INDEPENDENT_VERIFICATION")
    verdict = read_json(report)
    require(verdict["status"] == "PASS" and not verdict["sklearn_loaded"], "Independent verification failed")
    status = read_json(path) | monitor.record()
    if status["mode"] == "real":
        status["real_data_opens"] += verdict["real_data_opens"]
    require(not any(hygiene().values()), "Final directory hygiene failure")
    write_json(path, status | dict(status="PASS", verification_sha256=sha(report), hygiene=0))

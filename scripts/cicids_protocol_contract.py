"""Repaired CICIDS2017 split definitions, calibration contracts, and evaluation schemas."""
from functools import cache
import csv
import hashlib
import io
from itertools import combinations, product
import json
from pathlib import Path
import re
import statistics
import zipfile

from cicids_runtime_support import (AccessAudit as BaseAudit, GIB, HERE, array_sha, digest, guard_path,
                            load_ledger, read_archive, read_json, require, snapshot, prediction)
import numpy as np
from scipy.stats import binom

ROOT = HERE.parents[1]
DATA = ROOT.parent / (
    "Dot\u79d1\u7814\u6210\u679c\u6c47\u603b/"
    "SA-AHFS_R38_\u81ea\u4e3b\u771f\u5b9e\u6570\u636e\u96c6\u5efa\u8bbe_20261206/data")
HISTORY = {f"DEC{number}": HERE.parent / folder for number, folder in {
    107: "SA_AHFS_dec107_paper1_formal_experiments_20261210/paper1_real_out",
    115: "SA_AHFS_dec115_tail_mechanism_audit_20261212/real_out",
    119: "SA_AHFS_dec119_r38_mechanism_compass_20261212/real_out",
    137: "SA_AHFS_dec137_ui208_ui209_joint_audit_and_min24_plan_20261215/real_out",
    140: "SA_AHFS_dec140_ui216_e1a_rep_conv_diag_20261215/real_out",
    144: "SA_AHFS_dec144_ui220_full_protocol_mlp200_cal_audit_20261216/real_out",
}.items()}
DATA_PINS = {
    "FIT_X.npz": "89e51e0778ae7506a4a0f9bfcfd2ebec0306091c4235b7a1649f6848669b3694",
    "FIT_META.npz": "7ac05273e349df8b615ec8e14b768411d69a00cd9b1871e7a55b69cd841b73f2",
    "CAL_X.npz": "669347a0c9704e747188335e336aa4c77f34cc4286847cebb8bb7430527238a0",
    "CAL_META.npz": "870353f5b17e814b1f2ec7b2c6aa7ceefb58e7ee21e7986c523fc20e3f30d753",
    "DEV_X.npz": "a96ed9273227ce8b47c3ad9e18435f6fe3e61c9f3b84632fc6aa4e764f7d3b69",
    "DEV_META.npz": "5699458ac79e4f77df00a94a03ebb3a5225d79a0b5153948408a363f40e85059",
}
DEC140_PINS = {
    ".npz": "2bd8aee48610a9b6c8293ee4918ba3a55f3f54dac6a9511286b7fd5aee5c4611",
    ".json": "1531c6dc58a0be74d83efc2dfa3b1f5a9019569869dec34227208d74de2c215e",
}
IDENTITY_PIN = "fad414649fc0b6192b90582267a543cc026a84d43ab9846989f610ced845c1e8"
R38_COLUMNS = tuple(j for j in range(77) if j not in (31, 32, 49))
ATTACK_FOLD = {35051: 0, 35054: 1, 95546: 1, 35050: 2, 158524: 2}
SCOPES = ("R38_F0", "R38_F1", "R38_F2", "R38_T2")
SEEDS = (42, 1024, 2025)
METHODS = ("G_Full", "TLSG_FS_AS", "RF_MDI", "MI", "L1_LR", "All_features")

CLFS = ("RF100", "HGB", "LR", "MLP200")
NON_MLP = CLFS[:3]
UNITS = tuple(product(SCOPES, SEEDS, METHODS))
TARGETS = tuple(unit for unit in UNITS if unit[0] != "R38_T2" and unit[:2] != ("R38_F0", 42))
DEC140_UNIT = ("R38_F0", 42, "G_Full")
REAL_META = {"FIT": (249610, 162093, 27484), "CAL": (40131, 0, 12222),
             "DEV": (45657, 6301, 12163)}
REAL_BANK = {"FIT": 249472, "CAL": 40063, "DEV": 45611}
REAL_SCOPE = dict(zip(SCOPES, ((59907, 189703), (218869, 30741), (220444, 29166), (249610, 45657))))
MLP_CONFIG = dict(hidden_layer_sizes=[64, 32], activation="relu", alpha=1e-4, batch_size=512,
                  learning_rate_init=1e-3, max_iter=200, early_stopping=False)
PPM = (2000, 5000, 10000)
FIXED = "fixed_0p5"
PRIMARY, EMPIRICAL = "cal_cl_tol95@10000ppm", "cal_cl_emp@10000ppm"
POINTS = (FIXED, *(f"cal_cl_{rule}@{p}ppm" for rule in ("emp", "tol95") for p in PPM))
AUDIT_POINTS = (PRIMARY, EMPIRICAL, "cal_cl_tol95@5000ppm", "cal_cl_tol95@2000ppm", FIXED)

RANK = ("ROC_AUC", "PR_AUC", *(f"{u}_pAUC_{p}ppm" for u in ("flow", "cMax") for p in PPM),
        "dual_1pct_reachable_pct")
OPERATING = ("tp", "fp", "tn", "fn", "Acc", "Prec", "Rec", "F1", "Macro_F1", "MCC", "FPR", "FNR",
             "WCR", "pure_cFPR", "pure_ben_row_fpr", "mixed_ben_fp", "mixed_ben_n", "mixed_ben_fpr",
             "giant_closure_fp", "threshold")
AGG_METRICS = (*RANK, *OPERATING[:-1])
LOWER_IS_BETTER = {"fp", "fn", "FPR", "FNR", "pure_cFPR", "pure_ben_row_fpr", "mixed_ben_fp",
                   "mixed_ben_fpr", "giant_closure_fp"}

SINGLE_RSS, TREE_RSS = int(1.2 * GIB), 4 * GIB
PAUSE_RSS, RESUME_RSS = int(3.2 * GIB), int(2.8 * GIB)
LIMITS = SINGLE_RSS, TREE_RSS, PAUSE_RSS, RESUME_RSS
RUN_CAP, VERIFY_CAP, COMBINED_CAP = 500.0, 80.0, 600.0
MAX_WORKERS = 7
TABLES = tuple(f"DEC145_R38_TABLE{i}_{name}.csv" for i, name in enumerate((
    "REFIT_PARITY_AND_CAL_AUDIT_144", "FULL_288_ALL_OP_POINTS", "MULTISEED_SUMMARY_AND_RANKS",
    "PAIRED_STATS_AND_HOLM", "EFFICIENCY_AND_COMPRESSION"), 1))
SUMMARY, PREP, LEDGER = "DEC145_R38_SUMMARY.json", "DEC145_R38_PREPARATION.json", "FIT_LEDGER.json"
RUN, VERIFY = "DEC145_R38_RUN_RECEIPT.json", "DEC145_R38_INDEPENDENT_VERIFICATION.json"
RUNNER, SCORER, VERIFIER = ("run_dec145_r38_cal144.py", "score_dec145_r38_full288.py",
                            "verify_dec145_r38_independent.py")
BLOCKED = re.compile(r"^(ait|inner|sealed|test)", re.I)
PARITY_METRICS = ("ROC_AUC", "cMax_pAUC_10000ppm")
KEY_METRICS = ("MCC", "Macro_F1", "Rec", "WCR", "pure_cFPR", "cMax_pAUC_10000ppm",
               "flow_pAUC_10000ppm", "dual_1pct_reachable_pct")
PARITY_LIMITS = dict(ROC_AUC=0.001, cMax_pAUC_10000ppm=0.005)
PARITY_REVIEW = 0.001
DEC144_DELTA = "DEC144_TABLE6_MLP200_VS_MLP30_PAIRED_DELTA.csv"
DEC144_DELTA_PIN = "67c598eee62a4b7f86b82b0675ece04cc6db7aabae8bbdc7b53573f6c0d14bbe"
AGG_SCOPES = ("Unseen_3scope_mean", "Unseen_3scope_worst", "All_4scope_mean")
TABLE_KEYS = (("scope", "seed", "method", "clf"), ("scope", "seed", "method", "clf", "operating_point"),
              ("scope", "clf", "operating_point", "metric", "method"),
              ("unit_family", "operating_point", "metric", "baseline"), ("scope", "method", "clf"))
RECIPE = ("scaler_mean", "scaler_scale", "scaler_var", "fit_medians", "lr_coef", "lr_intercept")
CODE_PINS = {
    "DEC107": ("dec107_paper1_contract.py", "19c2c7d1bc11adb0b6717da4d957fdc9370f0f9ecdf26f33e144bd8ff2d1b52a"),
    "DEC115": ("run_dec115_tail_mechanism.py", "c31cc0d98895a7df43f55b04180cd6faf3c348aa2ff902beddd32c548b38c43c"),
    "DEC119": ("run_dec119_r38_compass.py", "999696709e88ed3ea8b893b2d5c479d4ac6dccbecbe75cc5e8ec48667ea3a5ed"),
    "DEC137": ("run_dec137_min24.py", "5a62c13033f6e91906cc91cc1a5c7240d4ef7a67c558cad16a5502eda608862e"),
    "DEC140": ("run_dec140_e1a.py", "50b9232c90566b240f6bfc8cbdc0480f3976aabcb59e81c9c08f18fde68cf62e"),
    "DEC144": ("run_dec144_r38_mlp200.py", "2a9447fad7fca7c00ce8cc616afcb14a9f23608e8ed8039cd694cd080943e9dd"),
}


def output_path(path):
    path = guard_path(path.absolute(), HERE)
    require(not any(BLOCKED.search(p) for p in path.relative_to(HERE).parts)
            and not (path / "DEC145_AIT_PREPARATION.json").exists(), "Cross-track output path")
    return path


def history_names(path, root):
    rel = path.relative_to(root)
    if any(BLOCKED.search(p) for p in rel.parts):
        return False
    if rel.parts[0] == "models":
        return len(rel.parts) == 2 and path.suffix in (".npz", ".sha256", ".json")
    if rel.parts[0] in ("stage_a", "upstream"):
        return len(rel.parts) == 2 and path.name.startswith("R38_") and path.suffix in (".json", ".npz", ".sha256")
    if root == HISTORY["DEC144"] and len(rel.parts) == 1 and path.name in (DEC144_DELTA, "FIT_LEDGER.json"):
        return True
    return len(rel.parts) == 1 and path.name in {f"{scope}.json" for scope in SCOPES}


class AccessAudit(BaseAudit):
    def __init__(self, mode, out):
        super().__init__(mode, out, (DATA / n for n in DATA_PINS), HISTORY.values(), BLOCKED, history_names)
        self.cal_features_allowed = False
        self.upstream_cal_opens = 0

    def check(self, event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(args[0]).absolute() if isinstance(args[0], str) else None
            if path in {root / name for root in (DATA, self.out / "_fixtures")
                        for name in ("CAL_X.npz", "CAL_META.npz")}:
                flags = args[2]
                # This gate applies to reading CAL features during prediction, not synthetic fixture writes.
                if flags & 3 == 0 and not self.cal_features_allowed:
                    self.upstream_cal_opens += 1
                    raise PermissionError("CAL archives are unavailable during selection or fitting")
        super().check(event, args)


def data_path(out, mode, name):
    require(name in DATA_PINS and mode in ("synthetic", "real"), "Unregistered R38 input")
    root = DATA if mode == "real" else output_path(out) / "_fixtures"
    return guard_path(root / name, root)


def history_root(out, mode, source):
    require(source in HISTORY, f"Invalid R38 history source: {source}")
    root = HISTORY[source] if mode == "real" else out / "_fixtures" / source
    return guard_path(root, HERE.parent if mode == "real" else out)


def history_path(out, mode, source, name):
    root = history_root(out, mode, source)
    path = guard_path(root / name, root)
    require(history_names(path, root), f"Unregistered R38 history path: {path}")
    return path


def history_snapshot(out, mode):
    return snapshot({src: history_root(out, mode, src) for src in HISTORY})


def verify_pins(out, mode, audit):
    locked = DATA_PINS if mode == "real" else read_json(out / "_fixtures/PINS.json")
    audit.cal_features_allowed = True
    try:
        actual = {name: digest(data_path(out, mode, name)) for name in DATA_PINS}
    finally:
        audit.cal_features_allowed = False
    require(locked == actual, "R38 archive SHA-256 drift")
    return actual


def split_metadata(out, mode, scopes=SCOPES, *, fit_only=False, audit=None):
    data, stats = {}, {}
    parts = ("FIT",) if fit_only else ("FIT", "CAL", "DEV")
    require(not fit_only or "R38_T2" not in scopes, "FIT-only metadata is for outer refit bundles")
    for part in parts:
        if audit is not None and part == "CAL":
            audit.cal_features_allowed = True
        try:
            with np.load(data_path(out, mode, f"{part}_META.npz"), allow_pickle=False) as archive:
                meta = {key: archive[key] for key in ("y", "closure_id", "day", "pure_benign", "row_id")}
        finally:
            if audit is not None:
                audit.cal_features_allowed = False
        y, group = meta["y"], meta["closure_id"]
        pure = ~np.isin(group, np.unique(group[y == 1]))
        require(all(a.shape == (len(y),) for a in meta.values()) and set(np.unique(y)) ==
                ({0} if part == "CAL" else {0, 1}) and np.array_equal(pure, meta["pure_benign"])
                and len(np.unique(meta["row_id"])) == len(y), f"R38 metadata drift: {part}")
        stats[part] = (len(y), int(y.sum()), len(np.unique(group)))
        data[part] = meta
    require(mode != "real" or all(stats[part] == REAL_META[part] for part in parts), f"R38 support drift: {stats}")
    overlap = {}
    for a, b in combinations(data, 2):
        for key in ("row_id", "closure_id"):
            overlap[f"{a}_{b}_{key}"] = len(np.intersect1d(data[a][key], data[b][key]))
    require(not any(overlap.values()), f"R38 role overlap: {overlap}")

    fit = data["FIT"]
    group, day, pure = fit["closure_id"], fit["day"], fit["pure_benign"].astype(bool)
    require(set(group[~pure]) == set(ATTACK_FOLD), "R38 attack closure drift")
    fold = np.full(len(group), -1, dtype=np.int8)
    for closure, index in ATTACK_FOLD.items():
        fold[group == closure] = index
    for value in (2, 4):
        selected = pure & (day == value)
        fold[selected] = np.unique(group[selected], return_inverse=True)[1] % 3
    require((fold >= 0).all(), "Unassigned R38 fold rows")
    splits = {}
    for scope in scopes:
        index = SCOPES.index(scope)
        if scope == "R38_T2":
            fit_rows = np.arange(len(group))
            eval_rows = np.arange(len(data["DEV"]["y"]))
            evaluation = data["DEV"]
        else:
            fit_rows = np.flatnonzero(fold != index)
            eval_rows = np.flatnonzero(fold == index)
            evaluation = {key: value[eval_rows] for key, value in fit.items()}
            require(not np.intersect1d(group[fit_rows], evaluation["closure_id"]).size, "Outer fold closure overlap")
        require(mode != "real" or (len(fit_rows), len(eval_rows)) == REAL_SCOPE[scope],
                f"R38 fold count drift: {scope}")
        splits[scope] = dict(fit_rows=fit_rows, eval_rows=eval_rows, y_fit=fit["y"][fit_rows],
                             cal=data.get("CAL"), eval=evaluation)
    return splits, overlap


def bank_rows(out, mode, part, selections, mask, expected_rows):
    """Gather requested logical rows and columns in bounded decompression blocks."""
    path = data_path(out, mode, f"{part}_X.npz")
    cols = np.asarray(R38_COLUMNS)[list(mask)]
    with zipfile.ZipFile(path) as archive:
        with archive.open("index.npy") as stream:
            idx = np.lib.format.read_array(stream, allow_pickle=False)
        with archive.open("feature_names.npy") as stream:
            names = np.lib.format.read_array(stream, allow_pickle=False)
        with archive.open("bank.npy") as stream:
            schema = np.lib.format.read_magic(stream)
            require(schema in ((1, 0), (2, 0)), f"Unexpected bank header {path}")
            header = np.lib.format.read_array_header_1_0 if schema == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = header(stream)
            require(len(shape) == 2 and shape[1] == len(names) == 77 and dtype in (np.float32, np.float64)
                    and idx.shape == (expected_rows,) and idx.dtype.kind in "iu"
                    and ((0 <= idx) & (idx < shape[0])).all()
                    and (mode != "real" or shape[0] == REAL_BANK[part]), f"Bank schema drift: {part}")
            result = {key: np.empty((len(rows), len(cols)), dtype=np.float64)
                      for key, rows in selections.items()}
            indices = {}
            for key, rows in selections.items():
                logical = idx[rows]
                order = np.argsort(logical, kind="stable")
                indices[key] = (logical[order], order)
            if fortran:
                selected = {col: j for j, col in enumerate(cols)}
                for col in range(int(cols[-1]) + 1):
                    raw = stream.read(shape[0] * dtype.itemsize)
                    require(len(raw) == shape[0] * dtype.itemsize, "Truncated bank column")
                    if col in selected:
                        column = np.frombuffer(raw, dtype=dtype)
                        for key, (logical, order) in indices.items():
                            result[key][order, selected[col]] = column[logical]
            else:
                for start in range(0, shape[0], 8192):
                    end = min(start + 8192, shape[0])
                    count = (end - start) * shape[1] * dtype.itemsize
                    raw = stream.read(count)
                    require(len(raw) == count, "Truncated bank block")
                    block = np.frombuffer(raw, dtype=dtype).reshape(-1, shape[1])
                    for key, (logical, order) in indices.items():
                        first, last = np.searchsorted(logical, (start, end))
                        result[key][order[first:last]] = block[np.ix_(logical[first:last] - start, cols)]
    return result


def impute(matrix, medians=None):
    if medians is None:
        medians = np.zeros(matrix.shape[1])
        for j, col in enumerate(matrix.T):
            good = np.isfinite(col)
            medians[j] = np.median(col[good]) if good.any() else 0.0
    np.copyto(matrix, medians, where=~np.isfinite(matrix))
    return medians


def fit_matrices(out, mode, labels, mask):
    fit, held = labels["fit_rows"], labels["eval_rows"]
    data = bank_rows(out, mode, "FIT", {"fit": fit, "holdout": held}, mask, len(fit) + len(held))
    medians = impute(data["fit"])
    impute(data["holdout"], medians)
    return data, medians


def predict_matrix(out, mode, n, mask, medians, audit):
    audit.cal_features_allowed = True
    try:
        cal = bank_rows(out, mode, "CAL", {"cal": np.arange(n)}, mask, n)["cal"]
    finally:
        audit.cal_features_allowed = False
    impute(cal, medians)
    return cal


def unit_id(unit):
    scope, seed, method = unit
    return f"{scope}__s{seed}__{method}"


def mask_hash(mask):
    return hashlib.sha256(json.dumps(list(mask), separators=(",", ":")).encode()).hexdigest()


def model_id(unit, clf):
    return f"{unit_id(unit)}__{clf}"


def historical_source(unit, clf):
    if unit[2] != "G_Full":
        return "DEC107"
    return "DEC115" if clf in ("RF100", "HGB") else "DEC119"


def native_source(unit, clf):
    if clf == "MLP200":
        return "DEC140" if unit == DEC140_UNIT else "DEC144"
    if unit[:2] == ("R38_F0", 42):
        return "DEC137"
    if unit[0] == "R38_T2":
        return historical_source(unit, clf)
    return "DEC145"


def resolve(out, mode, *, crosscheck=True):
    """Bind the published mask index, the frozen selectors and exact model paths."""
    historical = mode == "real"
    identity = read_json(HISTORY["DEC144"].parent / "dec144_full_identity_audit.json", IDENTITY_PIN) if historical else None
    code_pins = {}
    if historical:
        for src, (name, pin) in CODE_PINS.items():
            require(digest(HISTORY[src].parent / name) == pin, f"Historical CAL protocol code drift: {src}")
            code_pins[src] = pin
        ledger144 = read_json(history_path(out, mode, "DEC144", "FIT_LEDGER.json"))["records"]
    masks, selection, paths = {}, {}, {}
    for scope, seed in product(SCOPES, SEEDS):
        prefix = f"{scope}__s{seed}"
        if historical:
            stage = read_json(history_path(out, mode, "DEC115", f"stage_a/{prefix}.json"))
            require((stage["scope"], stage["seed"]) == (scope, seed)
                    and stage["preprocess_id"] == ("39cd278f13435983" if scope == "R38_T2" else None),
                    f"DEC-115 FIT provenance drift: {prefix}")
            ns = history_path(out, mode, "DEC107", f"{scope}.json")
            manifest = read_json(ns)
            require((manifest["scope"], manifest["mode"], manifest["fit_rows"]) == (scope, mode, REAL_SCOPE[scope][0]),
                    f"DEC-107 FIT manifest drift: {scope}")
            if crosscheck:
                def upstream(name, kind, fit_seed, *keys, stage_pin=None):
                    path = history_path(out, mode, "DEC107", f"upstream/{name}.npz")
                    pin = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
                    require(digest(path) == pin and (stage_pin is None or stage_pin == pin),
                            f"DEC-107 upstream checkpoint digest drift: {name}")
                    with np.load(path, allow_pickle=False) as z:
                        meta = json.loads(z["metadata"].item())
                        require((meta["scope"], meta["mode"], meta["seed"], meta["kind"], meta["rows"])
                                == (scope, mode, fit_seed, kind, REAL_SCOPE[scope][0]),
                                f"DEC-107 upstream FIT identity drift: {name}")
                        return [z[key][:15] for key in keys]

                tls, rf = upstream(f"{prefix}__TLSG", "TLSG", seed, "TLSG_FS_AS", "RF_MDI",
                                   stage_pin=stage["upstream_sha256"])
                lasso, = upstream(f"{prefix}__L1_LR", "L1_LR", seed, "L1_LR")
                mi, = upstream(f"{scope}__shared__filters", "filters", None, "MI", stage_pin=stage["filters_sha256"])
                raw = (stage["arms"]["G"]["mask_15"], tls, rf, mi, lasso, range(74))
            else:
                raw = (identity["masks_72"][prefix][m]["canon"] for m in METHODS)
        else:
            rng = np.random.default_rng(seed + SCOPES.index(scope))
            raw = (*[rng.choice(74, 15, replace=False) for _ in METHODS[:-1]], range(74))
        for method, cols in zip(METHODS, raw, strict=True):
            unit = scope, seed, method
            mask = tuple(sorted(int(j) for j in cols))
            k = 74 if method == "All_features" else 15
            require(len(set(mask)) == len(mask) == k and 0 <= mask[0] <= mask[-1] < 74, f"Invalid mask: {unit}")
            timing, basis, routing = None, None, None
            if historical:
                ref = identity["masks_72"][prefix][method]
                require(list(mask) == ref["canon"] and mask_hash(mask) == ref["canon_sha"],
                        f"Frozen mask mismatch: {unit}")
                if method == "G_Full":
                    timing = stage["arms"]["G"].get("selection_wall_s")
                    routing = stage["arms"]["G"].get("routing_wall_s")
                    basis = "DEC115_G_selection" if timing is not None else "DEC115_G_routing_only"
                else:
                    alias = manifest["models"][f"{seed}:RF100:{method}__k{k}"]
                    require(alias["mask"] == list(mask), f"DEC-107 manifest mask drift: {unit}")
                    timing, basis = alias.get("selection_wall_s"), "DEC107_manifest"
            masks[unit_id(unit)] = list(mask)
            selection[unit_id(unit)] = dict(upstream_selection_wall_s=timing, upstream_timing_basis=basis,
                                            upstream_routing_wall_s=routing)
            for clf in CLFS:
                src = native_source(unit, clf)
                refs = [src] if src != "DEC145" else [historical_source(unit, clf)]
                for origin in refs:
                    native = src != "DEC145"
                    name = f"{model_id(unit, clf)}.npz"
                    if origin == "DEC140":
                        name = "E1A_SS_MLP200.npz"
                    elif historical and origin != "DEC144":
                        slot = identity["coverage_288"][model_id(unit, clf)]
                        hits = [hit for hit in slot["hits"] if hit["src"] == origin and hit["has_cal"] == native]
                        require(len(hits) == 1, f"Missing or ambiguous historical artifact: {unit}/{clf}")
                        name = hits[0]["name"]
                        require(name.endswith(".npz") and "/" not in name and "\\" not in name, "Invalid frozen filename")
                    path = history_path(out, mode, origin, f"models/{name}")
                    pin = side = None
                    if historical and origin == "DEC107":
                        pin = manifest["models"][f"{seed}:{clf}:{method}__k{k}"]["file_sha256"]
                    elif historical and origin == "DEC144":
                        hashes = ledger144[unit_id(unit)]
                        require(hashes["status"] == "committed", f"Uncommitted DEC-144 reuse: {unit}")
                        pin, side = (hashes["sha256"][ext] for ext in ("npz", "json"))
                    paths[model_id(unit, clf)] = dict(source=origin, name=path.name, native=native,
                                                       file_sha256=pin, sidecar_sha256=side)
    require(len(masks) == 72 and len(paths) == 288 and sum(p["native"] for p in paths.values()) == 144,
            "R38 identity coverage mismatch")
    return masks, paths, selection, code_pins


def config(clf, seed):
    params = {
        "RF100": dict(n_estimators=100, max_features=5, min_samples_leaf=4, class_weight=None, n_jobs=1),
        "HGB": dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                    l2_regularization=1.0, early_stopping=False),
        "LR": dict(solver="lbfgs", C=1.0, max_iter=500),
        "MLP200": MLP_CONFIG,
    }
    return params[clf] | {"random_state": seed}


def read_model(out, mode, unit, clf, labels, prep, *, own=False, predictions=True):
    identity = model_id(unit, clf)
    ref = prep["artifacts"][identity]
    source = "DEC145" if own else ref["source"]
    native = own or ref["native"]
    path = out / "models" / f"{identity}.npz" if own else history_path(out, mode, source, f"models/{ref['name']}")
    role = "dev" if unit[0] == "R38_T2" else "holdout"
    meta = None
    if source in ("DEC137", "DEC140", "DEC144", "DEC145", "DEC119"):
        meta = read_json(path.with_suffix(".json"), ref["sidecar_sha256"] if not own else None)
    plain = source in ("DEC140", "DEC144", "DEC145")
    pin = (meta.get("file_sha256", meta.get("npz_sha256")) if meta else
           path.with_suffix(".sha256").read_text(encoding="ascii").strip())
    if source == "DEC140" and mode == "real":
        require(pin == DEC140_PINS[".npz"] and digest(path.with_suffix(".json")) == DEC140_PINS[".json"],
                "DEC-140 reused checkpoint pin mismatch")
    require(pin is not None, f"No checkpoint digest: {path}")
    if not own and ref["file_sha256"]:
        require(pin == ref["file_sha256"], f"Historical R38 manifest digest drift: {path}")
    recipe_keys = (set(RECIPE) if clf == "LR" else {"fit_medians"}) if own else (
        set(RECIPE[:4]) if source == "DEC144" else set())
    stored = {role, "mask"} | ({"cal"} if native else set()) | recipe_keys | (set() if plain else {"metadata"})
    selected = stored if predictions else stored - {role, "cal"} - recipe_keys
    a = read_archive(path, sidecar=pin, expected_keys=stored, keys=selected)
    if not plain:
        embedded = a.pop("metadata")
        if meta is None:
            meta = embedded
        else:
            require(all(meta.get(k) == v for k, v in embedded.items()), f"Sidecar/embedded metadata drift: {path}")
    mask = prep["masks"][unit_id(unit)]
    want_clf = "MLP" if source == "DEC140" else clf
    require(meta["scope"] == unit[0] and meta["seed"] == unit[1] and meta["mode"] == mode
            and meta.get("classifier", meta.get("clf")) == want_clf
            and np.array_equal(a["mask"], mask) and a["mask"].dtype.kind in "iu", f"R38 model identity drift: {path}")
    if source in ("DEC137", "DEC144", "DEC145"):
        require(meta["method"] == unit[2], f"R38 method drift: {path}")
    if "fit_rows" in meta:
        require(meta["fit_rows"] == len(labels["y_fit"]), f"R38 FIT support mismatch: {path}")
    cfg = meta["config"]
    params = (cfg["params"] if "params" in cfg else cfg).copy()
    if clf == "RF100":
        require(params["n_jobs"] in ((1,) if source in ("DEC137", "DEC145") else (3, 4)),
                f"R38 RF thread recipe drift: {path}")
        params["n_jobs"] = 1
    require(params == config(clf, unit[1]), f"R38 frozen estimator recipe drift: {path}")
    if clf == "MLP200":
        loss = meta["loss_curve"]
        require(meta["representation"] == "StandardScaler" and 0 < meta["n_iter"] <= 200
                and len(loss) == meta["n_iter"] and np.isfinite(loss).all() and meta["best_loss"] == min(loss)
                and meta["final_loss"] == loss[-1]
                and meta["stop_reason"] == ("tol_no_change" if meta["converged"] else "hit_max_iter"),
                f"Invalid R38 MLP200 telemetry: {path}")
    if own:
        require(meta["model_id"] == identity and meta["upstream_cal_opens"] == 0
                and meta["preprocessing_role"] == "fit", f"Refit CAL leakage or checkpoint drift: {path}")
    result = dict(meta=meta, source=source, path=str(path), file_sha256=pin)
    if predictions:
        if source == "DEC144":
            require(all(a[k].shape == (len(mask),) and a[k].dtype == np.float64
                        and np.isfinite(a[k]).all() and np.array_equal(a[k], meta[k]) for k in recipe_keys)
                    and (a["scaler_var"] >= 0).all() and (a["scaler_scale"] > 0).all(),
                    f"Invalid reused DEC-144 scaler recipe: {path}")
        for name in (role, "cal") if native else (role,):
            if name + "_sha256" in meta:
                require(meta[name + "_sha256"] == array_sha(a[name]), f"Vector digest drift: {path}/{name}")
        result.update(eval=prediction(a[role], len(labels["eval"]["y"]), path, double=plain),
                      cal=prediction(a["cal"], len(labels["cal"]["y"]), path, double=plain) if native else None,
                      recipe={k: a[k] for k in recipe_keys})
    return result


def telemetry(model, unit):
    meta = model["meta"]
    role = "dev" if unit[0] == "R38_T2" else "holdout"
    predict_eval = meta.get("predict_eval_wall_s", meta.get(f"infer_{role}_wall_s"))
    if predict_eval is None and model.get("cal") is None:
        predict_eval = meta.get("predict_wall_s")
    return dict(fit_wall_s=meta["fit_wall_s"], predict_eval_wall_s=predict_eval,
                predict_cal_wall_s=meta.get("predict_cal_wall_s", meta.get("infer_cal_wall_s")))


def dec144_correction(mode):
    if mode == "synthetic":
        return None
    raw = (HISTORY["DEC144"] / DEC144_DELTA).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DEC144_DELTA_PIN, "DEC-144 paired-delta table SHA-256 drift")
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    index = {(row["scope"], int(row["seed"]), row["method"]): row for row in rows}
    require(len(rows) == len(index) == 72 and set(index) == set(UNITS), "DEC-144 delta coverage drift")
    metrics = ("ROC_AUC", "PR_AUC", "flow_pAUC_10000ppm", "cMax_pAUC_10000ppm", "dual_1pct_reachable_pct",
               "fixed_0p5_MCC", "fixed_0p5_Rec", "fixed_0p5_Macro_F1", "fixed_0p5_WCR")
    means, positive, leading = {}, {}, {}
    for metric in metrics:
        field = f"delta_{metric}"
        by_method = {m: {s: statistics.mean(float(index[s, z, m][field]) for z in SEEDS) for s in SCOPES}
                     for m in METHODS}
        means[metric] = by_method
        positive[metric] = [m for m in METHODS if all(by_method[m][s] > 1e-12 for s in SCOPES)]
        leading[metric] = [s for s in SCOPES if all(by_method["G_Full"][s] - by_method[m][s] > 1e-12
                                                    for m in METHODS[1:])]
    return dict(source_table=DEC144_DELTA, source_sha256=DEC144_DELTA_PIN, seed_mean_deltas=means,
                four_scope_positive_methods=positive, g_full_strictly_largest_delta_scopes=leading,
                g_full_unique_four_scope_cMax_improvement=positive["cMax_pAUC_10000ppm"] == ["G_Full"])


def ledger_counts(records):
    counts = {name: sum(k.endswith(f"__{clf}") for k in records)
              for name, clf in (("rf_fits", "RF100"), ("hgb_fits", "HGB"), ("lr_fits", "LR"))}
    return dict(upstream_fits=0, mlp_fits=0, non_mlp_new_fits=len(records), ss_fits=counts["lr_fits"],
                reused_native_cal=144, **counts)


SLOTS = tuple(model_id(unit, clf) for unit in TARGETS for clf in NON_MLP)


def ledger(out, mode, *, complete=False):
    return load_ledger(out, mode, LEDGER, SLOTS, ledger_counts, complete=complete)


def read_prep(out, mode):
    prep = read_json(out / PREP)
    require(prep["mode"] == mode and prep["name"] == PREP and not any(prep["overlap"].values())
            and prep["upstream_selection_cal_opens"] == prep["upstream_preprocess_cal_opens"] == 0,
            "R38 CAL isolation contract drift")
    return prep


def group_peaks(scores, inverse, count):
    maxima = np.full(count, -np.inf)
    np.maximum.at(maxima, inverse, scores)
    return maxima


def ranking(scores, pos, pure_peaks):
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(scores) - 1]
    tp = np.cumsum(pos[order])[ends]
    fp = ends + 1 - tp
    recall = np.r_[0, tp] / tp[-1]
    metrics = dict(ROC_AUC=float(np.trapezoid(recall, np.r_[0, fp] / fp[-1])),
                   PR_AUC=float(np.sum(np.diff(recall) * (tp / (tp + fp)))))
    attacks = scores[pos]
    cutoffs = []
    for name, controls in (("flow", scores[~pos]), ("cMax", pure_peaks)):
        controls = np.sort(controls)
        spent = len(controls) - np.searchsorted(controls, attacks, side="left")
        for p in PPM:
            metrics[f"{name}_pAUC_{p}ppm"] = float(np.maximum(0, 1 - spent / (p / 1e6 * len(controls))).mean())
        cutoffs.append(controls[len(controls) - len(controls) // 100 - 1])
    metrics["dual_1pct_reachable_pct"] = 100 * int(np.count_nonzero(attacks > max(cutoffs))) / len(attacks)
    return metrics


@cache
def tolerance_budget(n, ppm):
    low, high = -1, n
    while high - low > 1:
        k = (low + high) // 2
        if binom.cdf(k, n, ppm / 1e6) <= 0.05:
            low = k
        else:
            high = k
    return low


def calibration(peaks):
    for rule in ("emp", "tol95"):
        for p in PPM:
            n = len(peaks)
            budget = n * p // 1_000_000 if rule == "emp" else tolerance_budget(n, p)
            index = n - budget - 1
            threshold = float(np.partition(peaks, index)[index]) if budget >= 0 else 1.0
            fired = int(np.count_nonzero(peaks > threshold))
            require(fired <= max(0, budget), "Strict CAL closure budget exceeded")
            yield f"cal_cl_{rule}@{p}ppm", dict(threshold=threshold, cal_k_budget=budget, cal_n_closures=n,
                                               cal_fp_closures=fired, cal_boundary_ties=int(np.sum(peaks == threshold)),
                                               cal_tolerance_certified=budget >= 0 if rule == "tol95" else None)


def divide(a, b):
    return a / b if b else 0.0

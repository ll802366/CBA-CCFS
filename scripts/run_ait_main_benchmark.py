"""Runner for the AIT Main symmetric comparison between CBA-CCFS and SHAP-15."""
import sys
from time import perf_counter

STARTED = perf_counter()
sys.dont_write_bytecode = True

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import math
import multiprocessing
import os
import types
import warnings

import ait_main_protocol_contract as c
import numpy as np


class RunnerMetrics:
    """DEC-107 tie handling and DEC-126 subtype metrics."""

    @staticmethod
    def calibrate(scores, y, denominator):
        ref = scores[y == 0]
        n = len(ref)
        budget = n // denominator if denominator is not None else None
        position = n - budget - 1 if budget is not None else None
        threshold = float(np.partition(ref, position)[position]) if position is not None else .5
        fp = int(np.count_nonzero(ref > threshold))
        c.require(n and (budget is None or fp <= budget), "Strict CAL certificate failed")
        return dict(threshold=threshold, cal_n=n, cal_fp=fp, cal_budget=budget, CAL_FPR=fp / n)

    @staticmethod
    def rank(scores, y):
        positive = y == 1
        npos, nneg = int(positive.sum()), int((~positive).sum())
        if not npos or not nneg:
            return dict.fromkeys(c.RANK)
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
        tp = np.cumsum(positive[order])[ends]
        fp = ends + 1 - tp
        tpr = np.r_[0, tp] / npos
        fpr = np.r_[0, fp] / nneg
        result = dict(ROC_AUC=float(np.trapezoid(tpr, fpr)), PR_AUC=float(np.sum(np.diff(tpr) * tp / (tp + fp))))
        benign = np.sort(scores[~positive])
        spent = nneg - np.searchsorted(benign, scores[positive], side="left")
        for ppm in c.PPM:
            result[f"flow_pAUC_{ppm}ppm"] = float(np.maximum(0, 1 - spent / (nneg * (ppm / 1e6))).mean())
        return result

    @staticmethod
    def point(scores, y, subtype, threshold):
        pos, hit = y == 1, scores > threshold
        tp, fp, tn, fn = (int(np.count_nonzero(v)) for v in (pos & hit, ~pos & hit, ~pos & ~hit, pos & ~hit))

        def div(num, den, empty=0.0):
            return num / den if den else empty

        counts = dict(tp=tp, fp=fp, tn=tn, fn=fn)
        result = dict(Acc=div(tp+tn, len(y)), Prec=div(tp, tp+fp), Rec=div(tp, tp+fn), F1=div(2*tp, 2*tp+fp+fn),
                      Macro_F1=.5*(div(2*tp, 2*tp+fp+fn) + div(2*tn, 2*tn+fp+fn)),
                      MCC=div(tp*tn-fp*fn, math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
                      FPR=div(fp, fp+tn, None), FNR=div(fn, tp+fn))
        ids, inverse = np.unique(subtype[pos], return_inverse=True)
        totals = np.bincount(inverse)
        hits = np.bincount(inverse[hit[pos]], minlength=len(ids))
        groups = {int(j): (int(n), int(k)) for j, n, k in zip(ids, totals, hits, strict=True)}
        for field, minimum in (("WCR", 1), ("WCR_ge10", 10), ("WCR_ge20", 20)):
            result[field] = min((k/n for n, k in groups.values() if n >= minimum), default=None)
        result["Macro_Subtype_Recall"] = math.fsum(k/n for n, k in groups.values()) / len(groups) if groups else None
        return counts | result, groups


def worker_audit(mode, out, cache_path):
    paths = [cache_path, c.PINNED["selector"][0]]
    return c.PathAudit(mode, out, paths).install()


def selector_worker(out, mode, cache_path, seed, x, y, proof):
    worker_audit(mode, out, cache_path)
    from threadpoolctl import threadpool_limits

    path, sha = c.PINNED["selector"]
    raw = path.read_bytes()
    c.require(c.hashlib.sha256(raw).hexdigest() == sha, "Pinned DEC-149 selector source changed")
    module = types.ModuleType("shap15_baseline")
    exec(compile(raw, str(path), "exec"), module.__dict__)
    fits = []

    def fit(tag, operation):
        c.require(tag in ("SHAP_RF300", "SHAP_XGB300") and tag not in fits, f"Invalid selector fit: {tag}")
        fits.append(tag)
        return c.recorded_fit(out, f"select:s{seed}:{tag}",
                              dict(kind="upstream", seed=seed, estimator=tag, shape=list(x.shape),
                                   fit_offsets_sha256=proof["selector_fit_offsets_sha256"]), operation)

    with threadpool_limits(limits=1):
        start = perf_counter()
        ordered, detail = module.select(x, y, fit, seed=seed)
        mask = sorted(ordered)
        c.write_json(out / f"select_s{seed}.json", proof | dict(mask=mask, mask_sha256=c.mask_hash(mask),
                     upstream_fits=fits, selector_source_sha256=sha, selection_wall_s=perf_counter() - start,
                     selector=detail), sealed=True)


def downstream_worker(out, mode, cache_path, data_sha, arm, seed, clf, mask):
    audit = worker_audit(mode, out, cache_path)
    from joblib import parallel_backend
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    factories = dict(RF100=RandomForestClassifier, HGB=HistGradientBoostingClassifier,
                     LR500=LogisticRegression, MLP200=MLPClassifier)
    cfg = c.config(clf, seed)
    params = cfg["params"].copy()
    if clf == "MLP200":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    model = factories[clf](**params)
    key = c.model_id(arm, seed, clf)
    cache = c.Cache(cache_path, mode, "fit")
    y = cache.fit_y()
    fields = dict(model=key, seed=seed, mask_sha256=c.mask_hash(mask), shape=[len(y), c.K])
    cols = np.asarray(mask)
    preprocess = None
    with threadpool_limits(limits=1), parallel_backend("threading"):
        X = cache.read("fit", "X_f32", "<f4", cols)
        medians = c.impute(X)
        scaler = None
        if cfg["scaler"]:
            scaler = StandardScaler()
            preprocess = f"{key}:StandardScaler"
            X = c.recorded_fit(out, preprocess, fields | dict(kind="preprocess", config=scaler.get_params(deep=False)),
                               lambda: scaler.fit_transform(X))
            c.require(X.dtype == np.float32, "FIT scaler upcast")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            c.recorded_fit(out, key, fields | dict(kind="downstream", config=cfg), lambda: model.fit(X, y))
        del X, y
        cache.finish_fit()
        fit = c.ledger_state(c.ledger_rows(out))[1][key]
        data = {}
        start = perf_counter()
        for role in c.PANELS:
            X = cache.read(role, "X_f32", "<f4", cols)
            c.impute(X, medians)
            if scaler is not None:
                X = scaler.transform(X)
                c.require(X.dtype == np.float32, f"{role} scaler upcast")
            data[role] = np.array(model.predict_proba(X)[:, 1], dtype=np.float64, copy=True)
            del X
        predict_wall = perf_counter() - start
    messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    c.write_checkpoint(out, key, dict(arm=arm, seed=seed, clf=clf, origin="fit", mode=mode, mask=mask,
                       config=cfg, fit_id=key, preprocess_fit_id=preprocess, fit_rows=fields["shape"][0],
                       fit_wall_s=fit["wall_s"], predict_wall_s=predict_wall, cache_sha256=data_sha,
                       phase_trace=["fit_features_and_labels", "all_fits_complete", "predict_cal_confirm_features"],
                       score_sha256={role: c.array_sha(p) for role, p in data.items()}, converged=not messages,
                       convergence_warnings=messages, real_data_opens=audit.real_data_opens,
                       n_iter=int(np.max(model.n_iter_)) if hasattr(model, "n_iter_") else None), data)


def run_tasks(operation, tasks, workers):
    if tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(operation, *args) for args in tasks]
            for job in jobs:
                job.result()


def selector_proof(y, seed, features, cache_sha):
    offsets = c.cohort_offsets(y, seed)
    return offsets, dict(seed=seed, cache_sha256=cache_sha, original_fit_shape=[len(y), c.WIDTH],
                         selector_fit_shape=[len(offsets), c.WIDTH],
                         selector_fit_support=np.bincount(y[offsets], minlength=2).tolist(), cap=12000,
                         selector_fit_offsets_sha256=c.array_sha(offsets), raw_feature_order=features)


def selector_jobs(out, mode, cache_path, cache_sha, features, score_only):
    cache = c.Cache(cache_path, mode, "select")
    y = cache.fit_y()
    proofs = {seed: selector_proof(y, seed, features, cache_sha) for seed in c.SEEDS}
    pending = [seed for seed in c.SEEDS if not (out / f"select_s{seed}.json").exists()]
    c.require(not (pending and score_only), "Score-only requires all sealed selector checkpoints")
    if pending:
        starts, _, _ = c.ledger_state(c.ledger_rows(out))
        c.require(not any(f"select:s{seed}:{tag}" in starts for seed in pending
                          for tag in ("SHAP_RF300", "SHAP_XGB300")),
                  "Interrupted selector already spent a fit reservation without a checkpoint")
        medians, nan_columns = cache.selector_medians()
        merged = np.unique(np.concatenate([proofs[seed][0] for seed in pending]))
        union = cache.read("fit", "X_f32", "<f4", np.arange(c.WIDTH), offsets=merged)
        c.impute(union, medians)
        tasks = []
        for seed in pending:
            offsets, proof = proofs[seed]
            x = union[np.searchsorted(merged, offsets)]
            tasks.append((out, mode, cache_path, seed, x, y[offsets],
                          proof | dict(selector_union_rows=len(merged), fit_nan_columns=nan_columns)))
        run_tasks(selector_worker, tasks, 3)
    selectors = {}
    for seed, (_, proof) in proofs.items():
        seal = c.read_json(out / f"select_s{seed}.json", sealed=True)
        c.require(all(seal[k] == v for k, v in proof.items()) and c.mask_hash(seal["mask"]) == seal["mask_sha256"]
                  and seal["selector_source_sha256"] == c.PINNED["selector"][1], f"Selector checkpoint drift: {seed}")
        selectors[seed] = seal
    return selectors


def check_local_meta(meta, arm, seed, clf, mask, mode, data_sha, fit_rows):
    c.require((meta["arm"], meta["seed"], meta["clf"], meta["mask"], meta["mode"], meta["cache_sha256"],
               meta["fit_rows"], meta["config"], meta["origin"])
              == (arm, seed, clf, mask, mode, data_sha, fit_rows, c.config(clf, seed), "fit"),
              f"Local checkpoint binding drift: {arm}/{seed}/{clf}")
    c.require(meta["phase_trace"] == ["fit_features_and_labels", "all_fits_complete", "predict_cal_confirm_features"]
              and all(math.isfinite(meta[k]) and meta[k] >= 0 for k in ("fit_wall_s", "predict_wall_s"))
              and meta["real_data_opens"] == (5 if mode == "real" else 0)
              and type(meta["converged"]) is bool and meta["converged"] == (not meta["convergence_warnings"]),
              "Local checkpoint phase, time, or convergence evidence drift")


def run(mode, score_only, started):
    c.check_python()
    out, allowed = c.paths(mode)
    # The selftest audit permits synthetic fixture reads and run-directory writes only.
    audit = c.PathAudit(mode, out, allowed).install()
    with c.WindowsBudget(started, c.RUN_CAP) as budget, c.lock(out / "_run.lock", wait=False):
        pins = c.read_pins(mode)
        units, model_pins, sidecar_pins = c.history_inventory(mode, pins, audit)
        protected = pins | model_pins | sidecar_pins
        before = c.snapshot(protected)
        c.require(mode != "real" or before["cache"]["bytes"] == 792922723, "AIT cache size changed")
        cache_path, data_sha = pins["cache"]
        scoring = c.Cache(cache_path, mode, "score")
        labels = scoring.labels()
        hashes = c.label_hashes(labels)
        features, names = scoring.dictionaries()
        fit_rows = len(scoring.rows["fit"])
        historical = c.read_history(mode, pins, units, model_pins, hashes, fit_rows, labels, names)
        older = c.read_csv(pins["table1"][0]), c.read_csv(pins["table2"][0])
        engine = RunnerMetrics()
        old_long, old_beds, _ = c.cards(engine, historical, labels, names)
        c.historical_parity(old_long, old_beds, older)  # Fail before any fit on a historical incompatibility.

        prior = c.read_json(out / c.RECEIPT, sealed=True) if (out / c.RECEIPT).exists() else None
        sources = {name: c.digest(c.ROOT / name) for name in (*c.SOURCES, *c.SPECS)}
        if prior:
            c.require(prior["sources"] == sources and prior["protected_before"] == before,
                      "Resume input or source checksums changed")
        if not score_only and prior is None:
            # Report missing real dependencies before reserving any fits.
            for library in ("numpy", "scikit-learn", "shap", "xgboost", "threadpoolctl"):
                importlib.metadata.version(library)
        ledger_before = c.ledger_state(c.ledger_rows(out))[2]
        selectors = selector_jobs(out, mode, cache_path, data_sha, features, score_only)
        masks = {c.G: {s: units[s]["models"]["RF100"]["mask"] for s in c.SEEDS},
                 c.SHAP: {s: selectors[s]["mask"] for s in c.SEEDS}}
        schedule = c.job_plan(masks)
        records = historical.copy()
        tasks = []
        starts, _, _ = c.ledger_state(c.ledger_rows(out))

        def read_job(arm, seed, clf, *, recover):
            key = c.model_id(arm, seed, clf)
            meta = c.checkpoint_meta(out, key, recover=recover)
            if meta is None:
                return False
            check_local_meta(meta, arm, seed, clf, masks[arm][seed], mode, data_sha, fit_rows)
            data = c.load_checkpoint(out, key, meta, labels)
            c.require(meta["score_sha256"] == {role: c.array_sha(p) for role, p in data.items()},
                      f"Local prediction identity drift: {key}")
            records[key] = meta, data
            return True

        for arm, seed, clf in schedule:
            if not read_job(arm, seed, clf, recover=True):
                key = c.model_id(arm, seed, clf)
                c.require(not score_only and key not in starts and f"{key}:StandardScaler" not in starts,
                          f"Cannot start missing checkpoint without an unused fit slot: {key}")
                tasks.append((out, mode, cache_path, data_sha, arm, seed, clf, masks[arm][seed]))
        run_tasks(downstream_worker, tasks, 4)
        worker_opens = 0
        for _, _, _, _, arm, seed, clf, _ in tasks:
            c.require(read_job(arm, seed, clf, recover=False), "Worker did not publish its checkpoint")
            worker_opens += records[c.model_id(arm, seed, clf)][0]["real_data_opens"]
        counts = c.check_fit_bindings(out, selectors, {k: r[0] for k, r in records.items()}, schedule, fit_rows)
        c.aliases(records, masks)
        c.require(len(records) == 27, "Model inventory changed")
        long, beds, slices = c.cards(engine, records, labels, names)
        tables, error = c.publication(long, beds, slices, selectors, records, masks, features, older, counts)
        for name, rows in zip(c.TABLES, tables, strict=True):
            c.write_csv(out / name, rows)
        after = c.snapshot(protected)
        c.require(before == after, "Protected historical files changed")
        index = c.model_index(records)
        c.write_json(out / c.SUMMARY, dict(status="PASS", mode=mode, primary_models=24, historical_models=3,
                     fit_ledger=counts, table_rows=dict(zip(c.TABLES, map(len, tables), strict=True)),
                     label_hashes=hashes, models=index, dec126_max_abs_diff=error, **c.SCIENCE), sealed=True)
        artifacts = {name: c.digest(out / name) for name in c.known_artifacts(out, schedule)}
        c.require(set(p.stem for p in (out / "models").glob("*.npz")) == {
            c.model_id(*job) for job in schedule}, "Unexpected local checkpoint inventory")
        hygiene = c.hygiene()
        stats = budget.facts()
        first_run = prior["first_completed_run_resources"] if prior else stats
        c.write_json(out / c.RECEIPT, dict(status="PASS", mode=mode, score_only=score_only, artifacts=artifacts,
                     sources=sources, models=index, fit_ledger=counts, prior_fit_ledger=ledger_before,
                     session_fits={k: counts[k]-ledger_before[k] for k in counts}, protected_before=before,
                     protected_after=after, worker_limits=dict(selection=3, downstream=4, rf_n_jobs=4),
                     first_completed_run_resources=first_run,
                     real_data_opens=audit.real_data_opens + worker_opens,
                     real_fits=counts["total"] if mode == "real" else 0,
                     hygiene=hygiene, **stats, **c.SCIENCE), sealed=True)
        budget.check()
    print(f"DEC-154 {mode} runner PASS, {counts['total']} reserved classifier fits, {len(tasks)} new downstream jobs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "real"), required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.score_only, STARTED)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()

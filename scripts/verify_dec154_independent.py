"""Reconstruct DEC-154 from raw predictions and labels without importing sklearn."""
import sys
from time import perf_counter

STARTED = perf_counter()
sys.dont_write_bytecode = True


class RejectSklearn:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "sklearn" or fullname.startswith("sklearn."):
            raise ImportError(f"DEC-154 verifier blocks {fullname}")
        return None


def sklearn_imported():
    return any(name == "sklearn" or name.startswith("sklearn.") for name in sys.modules)


def reject_sklearn():
    if sklearn_imported():
        raise RuntimeError("sklearn already imported in independent verifier")
    sys.meta_path.insert(0, RejectSklearn())


reject_sklearn()

import argparse
import math

import dec154_contract as c
import numpy as np


class IndependentMetrics:
    @staticmethod
    def calibrate(p, y, denominator):
        benign = np.sort(p[y == 0])
        n = benign.size
        c.require(n > 0, "CAL has no benign flows")
        budget = n // denominator if denominator else None
        threshold = float(benign[-1-budget]) if budget is not None else 0.5
        fp = n - int(np.searchsorted(benign, threshold, side="right"))
        c.require(budget is None or fp <= budget, "Independent CAL budget failed")
        return dict(threshold=threshold, CAL_FPR=fp / n, cal_n=n, cal_fp=fp, cal_budget=budget)

    @staticmethod
    def rank(p, y):
        order = np.argsort(p)
        scores, labels = p[order], y[order]
        starts = np.r_[0, np.flatnonzero(np.diff(scores) != 0) + 1]
        sizes = np.diff(np.r_[starts, p.size])
        event = np.add.reduceat(labels.astype(np.int64), starts)[::-1]
        nonevent = sizes[::-1] - event
        positives, negatives = int(event.sum()), int(nonevent.sum())
        if not positives or not negatives:
            return dict.fromkeys(c.RANK)
        tp, fp = event.cumsum(), nonevent.cumsum()
        prior_tp = tp - event
        auc = np.sum(nonevent * (tp + prior_tp) / (2.0 * positives * negatives))
        ap = np.sum((event / positives) * (tp / (tp + fp)))
        result = dict(ROC_AUC=float(auc), PR_AUC=float(ap))
        trailing = np.cumsum(nonevent)
        for ppm in c.PPM:
            weight = np.clip(1.0 - trailing / (negatives * (ppm / 1_000_000)), 0.0, 1.0)
            result[f"flow_pAUC_{ppm}ppm"] = float(np.dot(event, weight) / positives)
        return result

    @staticmethod
    def point(p, y, subtype, threshold):
        alarms = p > threshold
        codes = 2*y + alarms
        tn, fp, fn, tp = map(int, np.bincount(codes, minlength=4))
        positives, negatives = fn+tp, tn+fp
        alarms_n, quiet_n = tp+fp, fn+tn

        def quotient(numerator, denominator):
            return numerator / denominator if denominator else 0.0

        f_pos = quotient(tp, tp + 0.5*(fp+fn))
        f_neg = quotient(tn, tn + 0.5*(fp+fn))
        code_positive = subtype[y == 1]
        support = np.bincount(code_positive)
        hit = np.bincount(code_positive[alarms[y == 1]], minlength=support.size)
        by_subtype = {int(k): (int(support[k]), int(hit[k])) for k in np.flatnonzero(support)}
        recalls = [(n, p/n) for n, p in by_subtype.values()]
        result = dict(tp=tp, fp=fp, tn=tn, fn=fn, Acc=(tp+tn)/len(y), Prec=quotient(tp, alarms_n),
                      Rec=quotient(tp, positives), F1=f_pos, Macro_F1=(f_pos+f_neg)/2,
                      MCC=quotient(tp*tn-fp*fn, math.sqrt(positives*negatives*alarms_n*quiet_n)),
                      FPR=fp/negatives if negatives else None, FNR=quotient(fn, positives),
                      WCR=min((r for _, r in recalls), default=None),
                      WCR_ge10=min((r for n, r in recalls if n >= 10), default=None),
                      WCR_ge20=min((r for n, r in recalls if n >= 20), default=None),
                      Macro_Subtype_Recall=math.fsum(r for _, r in recalls)/len(recalls) if recalls else None)
        return result, by_subtype


def verify_selection(out, cache, cache_sha, names):
    result = {}
    y = cache.fit_y()
    for seed in c.SEEDS:
        select = c.read_json(out / f"select_s{seed}.json", sealed=True)
        detail = select["selector"]
        rng = np.random.default_rng(seed)
        cohorts = []
        for klass in (0, 1):
            positions = np.where(y == klass)[0]
            cohorts.append(positions if positions.size <= 6000 else rng.choice(positions, 6000, replace=False))
        offsets = np.sort(np.concatenate(cohorts)).astype("<i8")
        c.require((select["seed"], select["cache_sha256"], select["cap"], select["original_fit_shape"],
                   select["selector_fit_shape"], select["selector_fit_support"], select["selector_fit_offsets_sha256"],
                   select["raw_feature_order"], select["selector_source_sha256"])
                  == (seed, cache_sha, 12000, [len(y), c.WIDTH], [len(offsets), c.WIDTH], list(map(len, cohorts)),
                      c.array_sha(offsets), names, c.PINNED["selector"][1]), f"Selector cohort drift: {seed}")
        c.require(len(offsets) <= select["selector_union_rows"] <= 36000 and select["selection_wall_s"] >= 0,
                  f"Selector bounds drift: {seed}")
        nan_columns = select["fit_nan_columns"]
        c.require(nan_columns == sorted(set(nan_columns)) and all(0 <= x < c.WIDTH for x in nan_columns),
                  "Selector imputation evidence drift")
        importance = np.asarray([detail["rf_importance"], detail["xgb_importance"]], dtype=np.float64)
        c.require(importance.shape == (2, c.WIDTH) and np.isfinite(importance).all()
                  and (importance >= 0).all() and (importance.max(axis=1) > 0).all(), "Invalid SHAP importance")
        ranks = [np.argsort(np.argsort(-v, kind="stable")) + 1 for v in importance]
        a, b = ranks
        common = [i for i in range(c.WIDTH) if a[i] <= 20 and b[i] <= 20]
        union = [i for i in range(c.WIDTH) if a[i] <= 20 or b[i] <= 20]
        expected = sorted(union, key=lambda i: (i not in common, int(a[i]+b[i]), i))[:c.K]
        explain_rng = np.random.default_rng(seed)
        support = np.bincount(y[offsets], minlength=2)
        count = min(200, int(support.min()))
        explain = np.concatenate([explain_rng.choice(np.flatnonzero(y[offsets] == k), count, replace=False)
                                  for k in (0, 1)]).astype("<i8")
        c.require((detail["selector_seed"], detail["algorithm"], detail["native_15"], detail["fit_shape"],
                   detail["fit_classes"], detail["explain_n_per_class"], detail["explain_rows_without_replacement"],
                   detail["fit_explain_index_sha256"], detail["rf_trees"], detail["xgb_trees"],
                   detail["num_boost_round"], detail["upstream_calls"]) ==
                  (seed, "RF-XGB-TreeSHAP-C20Rank15-v1", False, select["selector_fit_shape"],
                   support.tolist(), count, True, c.array_sha(explain), 300, 600, 300, 2),
                  "Selector execution evidence drift")
        c.require(detail["rf_params"] == dict(n_estimators=300, max_depth=None, min_samples_split=10,
                                             min_samples_leaf=4, max_features="sqrt", random_state=seed, n_jobs=1)
                  and detail["xgb_params"] == dict(objective="multi:softprob", num_class=2, eval_metric="mlogloss",
                                                  learning_rate=.1, max_depth=8, subsample=.8, colsample_bytree=.8,
                                                  tree_method="hist", seed=seed, nthread=1), "Selector recipe drift")
        c.require(detail["rf_ranks"] == a.tolist() and detail["xgb_ranks"] == b.tolist()
                  and detail["common_top20"] == common and detail["union_top20"] == union
                  and detail["ordered_mask"] == expected and detail["canonical_set"] == sorted(expected)
                  and select["mask"] == sorted(expected) and c.mask_hash(select["mask"]) == select["mask_sha256"],
                  f"Selector ranking drift: {seed}")
        result[seed] = select
    return result


def compare_table(path, expected):
    actual = c.read_csv(path)
    fields = set().union(*(set(row) for row in expected))
    c.require(len(actual) == len(expected) and set(actual[0]) == fields, f"Table shape mismatch: {path.name}")
    error, int_mismatch = 0.0, 0
    for line, (have, want) in enumerate(zip(actual, expected, strict=True), 2):
        for key in fields:
            value = want.get(key)
            if type(value) is float:
                diff = abs(float(have[key]) - value)
                c.require(math.isfinite(diff) and diff <= c.TOL,
                          f"{path.name}:{line} {key} differs: {have[key]} vs {value}")
                error = max(error, diff)
            elif type(value) in (int, bool):
                int_mismatch += have[key] != str(c.csv_value(value))
                c.require(int_mismatch == 0,
                          f"{path.name}:{line} integer/boolean {key} differs: {have[key]} vs {value}")
            else:
                c.require(have[key] == ("" if value is None else c.csv_value(value)),
                          f"{path.name}:{line} {key} differs")
    c.require(int_mismatch == 0, f"Integer/boolean mismatches in {path.name}: {int_mismatch}")
    return error, int_mismatch


def ranking_invariance(out, expected):
    ranking = {}
    for name, rows in zip((c.TABLES[0], c.TABLES[2]), expected, strict=True):
        raw = c.read_csv(out / name)
        for published, row in zip(raw, rows, strict=True):
            if row.get("panel") != "AIT_CONFIRM" or row.get("row_type", "pooled") not in ("pooled", "per_bed"):
                continue
            key = (published["model"], published["testbed"])
            ranking.setdefault(key, []).append(tuple(
                float(published[field]) if published[field] else None for field in c.RANK))
    c.require(len(ranking) == 27*3 and all(len(v) == 4 for v in ranking.values()), "Ranking panel sizes differ")
    c.require(all(all(rank == values[0] for rank in values) for values in ranking.values()),
              "Ranking metrics changed between confirm operating points")
    return 0.0


def verify_local(out, jobs, masks, mode, cache_sha, fit_rows, labels):
    records = {}
    expected = {c.model_id(*job) for job in jobs}
    model_paths = set((out / "models").iterdir())
    c.require(model_paths == {p for key in expected for p in c.checkpoint_paths(out, key)},
              "Unexpected or missing files in local model inventory")
    for arm, seed, clf in jobs:
        key = c.model_id(arm, seed, clf)
        meta = c.checkpoint_meta(out, key)
        c.require(meta is not None and meta["arm"] == arm and meta["seed"] == seed and meta["clf"] == clf
                  and meta["origin"] == "fit" and meta["mode"] == mode and meta["fit_rows"] == fit_rows
                  and meta["cache_sha256"] == cache_sha and meta["mask"] == masks[arm][seed]
                  and meta["config"] == c.config(clf, seed) and all(
                      math.isfinite(meta[t]) and meta[t] >= 0 for t in ("fit_wall_s", "predict_wall_s"))
                  and meta["phase_trace"] == ["fit_features_and_labels", "all_fits_complete",
                                               "predict_cal_confirm_features"]
                  and meta["real_data_opens"] == (5 if mode == "real" else 0)
                  and meta["converged"] is (not meta["convergence_warnings"]), f"Model binding drift: {key}")
        if clf == "MLP200":
            c.require(type(meta["n_iter"]) is int and 0 < meta["n_iter"] <= 200, f"MLP iterations drift: {key}")
        data = c.load_checkpoint(out, key, meta, labels)
        c.require(meta["score_sha256"] == {role: c.array_sha(values) for role, values in data.items()},
                  f"Score hash mismatch: {key}")
        records[key] = meta, data
    return records


def verify(mode, started):
    c.check_python()
    out, allowed = c.paths(mode)
    audit = c.PathAudit(mode, out, allowed).install()
    with c.WindowsBudget(started, c.VERIFY_CAP) as budget, c.lock(out / "_run.lock", wait=False):
        receipt = c.read_json(out / c.RECEIPT, sealed=True)
        c.require(receipt["status"] == "PASS" and receipt["mode"] == mode
                  and all(receipt[k] == v for k, v in c.SCIENCE.items())
                  and receipt["hygiene"] == 0 and receipt["worker_limits"] == dict(selection=3, downstream=4, rf_n_jobs=4),
                  "Runner receipt scope mismatch")
        verify_resource_claims(receipt, c.RUN_CAP)
        verify_resource_claims(receipt["first_completed_run_resources"], c.RUN_CAP)
        c.require(receipt["sources"] == {name: c.digest(c.ROOT / name) for name in (*c.SOURCES, *c.SPECS)},
                  "Source or preregistration checksum mismatch")
        pins = c.read_pins(mode)
        units, model_pins, sidecar_pins = c.history_inventory(mode, pins, audit)
        protected = pins | model_pins | sidecar_pins
        before = c.snapshot(protected)
        c.require(before == receipt["protected_before"] == receipt["protected_after"]
                  and (mode != "real" or before["cache"]["bytes"] == 792922723), "Protected snapshot mismatch")
        cache_path, sha = pins["cache"]
        cache = c.Cache(cache_path, mode, "verify")
        labels = cache.labels()
        hashes = c.label_hashes(labels)
        names, subtypes = cache.dictionaries()
        fit_rows = len(cache.rows["fit"])
        selectors = verify_selection(out, cache, sha, names)
        masks = {c.G: {seed: units[seed]["models"]["RF100"]["mask"] for seed in c.SEEDS},
                 c.SHAP: {seed: selectors[seed]["mask"] for seed in c.SEEDS}}
        jobs = c.job_plan(masks)
        c.require(receipt["artifacts"] == {name: c.digest(out / name) for name in c.known_artifacts(out, jobs)},
                  "Runner artifact manifest mismatch")
        records = c.read_history(mode, pins, units, model_pins, hashes, fit_rows, labels, subtypes)
        records.update(verify_local(out, jobs, masks, mode, sha, fit_rows, labels))
        counts = c.check_fit_bindings(out, selectors, {key: r[0] for key, r in records.items()}, jobs, fit_rows)
        c.require(receipt["fit_ledger"] == counts and all(
            0 <= receipt["prior_fit_ledger"][k] <= counts[k]
            and receipt["session_fits"][k] == counts[k] - receipt["prior_fit_ledger"][k] for k in counts)
            and (not receipt["score_only"] or not any(receipt["session_fits"].values())), "Fit counts mismatch")
        c.require((mode == "real" and receipt["real_fits"] == counts["total"] and receipt["real_data_opens"] > 0)
                  or (mode == "selftest" and receipt["real_fits"] == receipt["real_data_opens"] == 0),
                  "Unexpected data access or fit counters")
        c.aliases(records, masks)
        index = c.model_index(records)
        c.require(len(index) == 27 and receipt["models"] == index, "Model catalog mismatch")
        long, beds, slices = c.cards(IndependentMetrics(), records, labels, subtypes)
        tables, parity_diff = c.publication(long, beds, slices, selectors, records, masks, names,
                                           (c.read_csv(pins["table1"][0]), c.read_csv(pins["table2"][0])), counts)
        diffs = [compare_table(out / name, rows) for name, rows in zip(c.TABLES, tables, strict=True)]
        invariance = ranking_invariance(out, (long, tables[2]))
        summary = c.read_json(out / c.SUMMARY, sealed=True)
        recorded_parity = summary.pop("dec126_max_abs_diff")
        summary.pop("canonical_sha256")
        c.require(0 <= recorded_parity <= c.TOL and abs(recorded_parity - parity_diff) <= c.TOL
                  and summary == dict(status="PASS", mode=mode, primary_models=24, historical_models=3,
                                      fit_ledger=counts, table_rows=dict(zip(c.TABLES, map(len, tables), strict=True)),
                                      label_hashes=hashes, models=index, **c.SCIENCE), "Summary mismatch")
        c.require(before == c.snapshot(protected), "Protected historical inputs changed during verification")
        hygiene = c.hygiene()
        resource = budget.facts()
        verify_resource_claims(resource, c.VERIFY_CAP)
        runner_wall = max(receipt["wall_s"], receipt["first_completed_run_resources"]["wall_s"])
        combined = runner_wall + resource["wall_s"]
        c.require(combined <= 480.0 and not sklearn_imported() and (mode != "selftest" or audit.real_data_opens == 0),
                  "Verifier runtime, import, or open contract failed")
        c.write_json(out / c.VERIFY, dict(status="PASS", mode=mode, models_checked=len(index),
                     table_rows=summary["table_rows"], max_abs_diff=max(parity_diff, *(f for f, _ in diffs)),
                     int_mismatch=sum(i for _, i in diffs), ranking_invariance=invariance, fit_ledger=counts,
                     runner_wall_s=runner_wall, combined_wall_s=combined,
                     real_data_opens=audit.real_data_opens, real_fits=0, sklearn_imported=False, hygiene=hygiene,
                     verified_run_receipt_sha256=c.digest(out / c.RECEIPT), protected_snapshot_unchanged=True,
                     **resource, **c.SCIENCE), sealed=True)
        budget.check()
    print(f"DEC-154 {mode} independent verification PASS, {len(index)} models, {len(tables)} tables")


def verify_resource_claims(facts, seconds):
    c.require(0 < facts["wall_s"] <= seconds and 0 < facts["peak_tree_rss_bytes"] <= c.RSS_CAP
              and 0 < facts["peak_job_commit_bytes"] <= facts["job_memory_limit_bytes"] <= c.RSS_CAP,
              "Resource ceiling exceeded or missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "real"), required=True)
    args = parser.parse_args()
    verify(args.mode, STARTED)


if __name__ == "__main__":
    main()

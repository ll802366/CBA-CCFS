"""Six-domain UI-228 equal-cohort G_Full selection using frozen functions."""
from functools import cache
import gc
from time import perf_counter
from types import SimpleNamespace

import dec150_common as c
import numpy as np
from scipy.stats import rankdata

PIN = {
    "s115": ("SA_AHFS_dec115_tail_mechanism_audit_20261212/run_dec115_tail_mechanism.py",
             "c31cc0d98895a7df43f55b04180cd6faf3c348aa2ff902beddd32c548b38c43c"),
    "s126": ("SA_AHFS_dec126_ait_g_full_plan0_20261213/dec126_plan0_training.py",
             "8bbd28f378fc0eccc71191e4228ff08eab44593f4b9d05479cca0e106fa89660"),
    "s102": ("SA_AHFS_dec102_tmpc_fs_sampling_fix_20261209/tmpc_fs_selector_dec102_sampling_fix.py",
             "257d70502698e35d4cfb217bb8b3b37a586f6d35403b02d4eb87d50b7793b5f6"),
    "s103": ("SA_AHFS_dec103_paper_grade_fs_20261209/tlsg_fs_selector.py",
             "b9a1ceaa617619f9738b2aa2b42d8776e53177fc7bab2fbd3a82f63167d318ee"),
    "t115": ("SA_AHFS_dec115_tail_mechanism_audit_20261212/dec115_tail_weights.py",
             "5c9cc5e666c08ac026e77f454ab15306def0ab16605269452680b73cdcb8f316"),
    "s107": ("SA_AHFS_dec107_paper1_formal_experiments_20261210/dec107_paper1_contract.py",
             "19c2c7d1bc11adb0b6717da4d957fdc9370f0f9ecdf26f33e144bd8ff2d1b52a"),
}
RHO_CLONE = .90


@cache
def frozen():
    # DEC115 runner and DEC103 are provenance pins in UI-228. Their CLI code is never executed.
    for key in ("s115", "s103"):
        path, pin = PIN[key]
        c.check(c.EX / path, pin)

    def functions(key, names, **kwargs):
        path, pin = PIN[key]
        return c.extract(c.EX / path, pin, names, np=np, rankdata=rankdata, gc=gc, **kwargs)

    k = functions("s102", ("_row_groups", "_members", "_balanced_groups", "_stratified_attacks",
                           "_training_rows", "_clone_similarity", "_clusters"),
                  K_FOLDS=2, MAX_TRAIN_ROWS=60000, RHO_CLONE=RHO_CLONE)
    g = functions("t115", ("_classes", "_weight_diagnostics", "weights_G", "weights_T", "split_gains_with_diag",
                           "route_hgb", "hgb_leaf_routes", "_route_diag", "route_rf_with_weights",
                           "route_hgb_with_weights", "simplex_normalize", "minimax_orders"))
    rank = functions("s107", ("exact_columnwise_rankdata",))
    ait = functions("s126", ("correlations", "cluster_matrices", "grouped_folds", "route_shared"),
                    c=SimpleNamespace(require=c.require))
    return k, g, rank, ait


class StopSupport(Exception):
    """Structural support condition that must stop the unit before any probe."""


def need(condition, message):
    if not condition:
        raise StopSupport(message)


def plan(domain, seed, x, y, groups, offsets, report):
    k, _, _, ait = frozen()
    negative, positive = [np.flatnonzero(y == label) for label in (0, 1)]
    active = np.flatnonzero(x.max(axis=0) != x.min(axis=0))
    pg, counts = np.unique(groups[positive], return_counts=True)
    ng = np.unique(groups[negative])
    report.update(active_indices=active.tolist(), class_support=[len(negative), len(positive)],
                  positive_group_counts={str(g): int(n) for g, n in zip(pg, counts, strict=True)},
                  negative_group_count=len(ng), folds=[])
    need(len(active) >= (25 if domain in c.R38 else 15), f"Only {len(active)} active cohort columns")
    need(min(len(negative), len(positive)) >= 2 and len(ng) >= 2, "Two-fold binary/benign support missing")
    if domain in c.R38:
        need(set(pg) == c.ATTACK_GROUPS[domain],
             f"R38 native training attack groups: expected {sorted(c.ATTACK_GROUPS[domain])}, got {pg.tolist()}")
        need(counts.min() >= 2, f"Singleton R38 attack groups: {pg[counts < 2].tolist()}")
        b, t = (np.zeros(len(y), dtype=np.intp) for _ in range(2))
        b[negative] = k._row_groups(groups[negative], negative, len(y), "benign_group_ids")
        t[positive] = k._row_groups(groups[positive], positive, len(y), "attack_group_ids")
        folds = np.empty(len(y), dtype=np.intp)
        folds[negative] = k._balanced_groups(b[negative], len(negative), 2, np.random.default_rng([seed, 0, 0]))
        folds[positive] = k._stratified_attacks(t[positive], len(positive), 2, np.random.default_rng([seed, 0, 1]))
        report["oof_rule"] = "benign whole-closure LPT; attack rows stratified within native groups"
    else:
        beds = c.TRAIN_BEDS[domain]
        need(set(pg) == set(ng) == beds,
             f"AIT beds by class: expected {sorted(beds)} for both, got {ng.tolist()} and {pg.tolist()}")
        try:
            folds, mapping, b, t = ait.grouped_folds(k, y, groups, seed)
        except ValueError as error:
            raise StopSupport(str(error)) from error
        report.update(oof_rule="whole-bed LPT", bed_folds=mapping)
    jobs = []
    for fold in (0, 1):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        train, held = ([int((y[idx] == label).sum()) for label in (0, 1)] for idx in (tr, va))
        overlap_benign = set(groups[tr][y[tr] == 0]) & set(groups[va][y[va] == 0])
        overlap_attack = set(groups[tr][y[tr] == 1]) & set(groups[va][y[va] == 1])
        overlap_all = set(groups[tr]) & set(groups[va])
        evidence = dict(fold=fold, train=train, held=held,
                        train_offsets_sha256=c.array_sha(offsets[tr], "<i8"),
                        held_offsets_sha256=c.array_sha(offsets[va], "<i8"),
                        overlap_rows=len(np.intersect1d(offsets[tr], offsets[va])),
                        overlap_negative_groups=len(overlap_benign), overlap_positive_groups=len(overlap_attack),
                        overlap_all_groups=len(overlap_all),
                        held_pos_by_group={str(g): int(((y[va] == 1) & (groups[va] == g)).sum()) for g in pg})
        report["folds"].append(evidence)
        need(min(train + held) > 0 and not evidence["overlap_rows"] and not overlap_benign,
             f"Fold {fold} lacks binary support or crosses benign closures")
        if domain in c.R38:
            need(overlap_attack == c.ATTACK_GROUPS[domain], f"Fold {fold} misses a native attack group")
        else:
            need(not overlap_all, f"AIT fold {fold} splits a bed")
        rows, weights, sampling = k._training_rows(tr, y, b, t, np.random.default_rng([seed, 0, fold, 0]))
        c.require(np.array_equal(rows, tr) and weights is None and not sampling["subsampled"],
                  "Unexpected second sample or weighting")
        evidence["sampling"] = sampling
        jobs.append((fold, tr, va))
    report["folds_sha256"] = c.array_sha(folds, "<i8")
    return active, jobs


def prepared(domain, seed, inputs, expected, load_s):
    x, y, groups, offsets, names, ids = inputs
    offsets = np.asarray(offsets, dtype="<i8")
    c.require(len(y) == len(groups) == len(offsets) == len(ids) == len(x) > 0
              and len(np.unique(ids)) == len(ids) and len(set(names)) == x.shape[1] == len(names)
              and np.isin(y, (0, 1)).all() and groups.dtype.kind in "iu"
              and offsets[0] >= 0 and (np.diff(offsets) > 0).all()
              and c.array_sha(offsets, "<i8") == expected, "Cohort offsets or input identity drift")
    y = np.asarray(y, dtype=np.int8)
    x = np.ascontiguousarray(x)
    nbad = int((~np.isfinite(x)).sum()) if domain in c.R38 else int(np.isnan(x).sum())
    med = c.impute(domain, x)
    report = dict(scope=domain, seed=seed, feature_names=names, selector_fit_offsets_sha256=expected,
                  fit_group_sha256=c.array_sha(groups, "<i8"), selector_target_sha256=c.array_sha(y, "u1"),
                  cohort_matrix_sha256=c.array_sha(x), cohort_imputed_entries=nbad,
                  imputation_medians_sha256=c.array_sha(med), n_unique_cohort_rows=len(y),
                  row_ids_sha256=c.array_sha(ids, "<i8"), fit_count=0, downstream_fits=0, mask=None,
                  probe_row_arch_exposures=0, row_use_count=0, row_arch_use_count=0,
                  timing=dict(cohort_load_s=load_s, C4_s=0., probe_fit_s=0., oof_route_s=0.),
                  frozen={key: value[1] for key, value in PIN.items()})
    try:
        active, jobs = plan(domain, seed, x, y, groups, offsets, report)
    except StopSupport as error:
        report.update(status="STOP_SUPPORT", reason=str(error))
        return report, None
    return report, (x, y, offsets, active, jobs)


def select(domain, seed, inputs, expected, folder=None, *, load_s=0., parity=False):
    started = perf_counter()
    report, prep = prepared(domain, seed, inputs, expected, load_s)
    timing = report["timing"]
    if prep is None:
        timing["selector_total_s"] = load_s + perf_counter() - started
        return report
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from threadpoolctl import threadpool_limits

    k, g, rank, ait = frozen()
    x, y, offsets, active, jobs = prep
    x = np.ascontiguousarray(x[:, active])
    raw = np.zeros((2, len(active)))
    attempts = []
    route_error = 0.
    with threadpool_limits(limits=1):
        tick = perf_counter()
        sim = k._clone_similarity(x, y) if domain in c.R38 else (
            ait.cluster_matrices(ait.correlations(rank, x, y))["C4"])
        clusters = k._clusters(sim, len(active))
        c.require(sorted(sum(clusters, [])) == list(range(len(active))), "C4 cluster partition drift")
        timing["C4_s"] = perf_counter() - tick
        for fold, tr, va in jobs:
            models = (
                ("RF", RandomForestClassifier(n_estimators=50, max_features=.5, max_depth=16,
                                              min_samples_leaf=2, random_state=seed+fold, n_jobs=1)),
                ("HGB", HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=31, learning_rate=.1,
                                                      early_stopping=False, random_state=seed+fold)),
            )
            xtr, ytr, xva, yva = x[tr], y[tr], x[va], y[va]
            for j, (arch, model) in enumerate(models):
                name = "RF50" if arch == "RF" else "HGB60"
                tick = perf_counter()
                if folder is not None:
                    ticket = c.fit_model(model, xtr, ytr, folder / f"up_{fold}_{name}.attempt.json")
                else:
                    model.fit(xtr, ytr)
                    ticket = dict(status="COMPLETE", fit_wall_s=perf_counter()-tick)
                timing["probe_fit_s"] += ticket["fit_wall_s"]
                tick = perf_counter()
                scores = model.predict_proba(xva)[:, 1]
                weights, diagnostics = g.weights_G(yva, scores)
                route = g.route_rf_with_weights if arch == "RF" else g.route_hgb_with_weights
                if parity:
                    alt = raw[j].copy()
                    ait.route_shared(g, arch, model, xva, yva, scores, (alt, np.zeros_like(alt)))
                _, tree = route(model, xva, yva, weights, out=raw[j])
                if parity:
                    route_error = max(route_error, float(np.max(np.abs(alt - raw[j]))))
                    c.require(np.array_equal(alt, raw[j]), "DEC-115/126 G route mismatch")
                elapsed = perf_counter() - tick
                timing["oof_route_s"] += elapsed
                attempts.append(dict(fold=fold, arch=name, shape=list(xtr.shape),
                                     offsets_sha256=c.array_sha(offsets[tr], "<i8"),
                                     oof_sha256=c.array_sha(scores, "<f8"), weights=diagnostics, tree=tree,
                                     config=model.get_params(deep=False), sample_weight=False, route_s=elapsed, **ticket))
    scores = g.simplex_normalize(raw)
    individual, order = g.minimax_orders(*scores, clusters)
    mask = sorted(active[order[:15]].tolist())
    n = len(y)
    c.mask_check(mask, len(report["feature_names"]))
    timing["selector_total_s"] = load_s + perf_counter() - started
    report.update(status="PASS", mask=mask, fit_count=len(attempts), upstream_attempts=attempts,
                  selected_names=[report["feature_names"][j] for j in mask], mask_le_i8_sha256=c.array_sha(mask, "<i8"),
                  order=active[order].tolist(), individual=active[individual].tolist(),
                  rf=scores[0], hgb=scores[1], clusters=clusters, C4_sha256=c.array_sha(sim, "<f8"),
                  probe_train_cohort_row_instances=n, supervised_coverage_row_instances=n,
                  probe_row_arch_exposures=2*n, row_use_count=3, row_arch_use_count=5,
                  route_parity_max_abs_diff=route_error if parity else None)
    return report

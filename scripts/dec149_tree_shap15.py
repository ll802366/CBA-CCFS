"""UI-225-D | RF-XGB-TreeSHAP-C20Rank15 (adaptation; not an author 15-column arm).
Can Kilic & Gokhan Sengul, IEEE Access 14 (2026): 90926-90936.
DOI 10.1109/ACCESS.2026.3703481, II.B, II.D-F, III.A, tables 3-4.
Only the coordinator supplies eligible FIT predictors and original binary labels.
No file I/O, source identifiers, thresholds, validation, downstream fits or tuning.
"""
import hashlib
from time import perf_counter

import numpy as np


def _rank15(a, b):
    """Distinct original indices, with deterministic tie breaks."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 20:
        raise ValueError("two full rankings with >=20 eligible columns required")
    if not np.isfinite([a,b]).all() or np.any(a < 0) or np.any(b < 0):
        raise ValueError("bad SHAP importance")
    if not (a.max() > 0 and b.max() > 0):
        raise ValueError("degenerate TreeSHAP scores")
    d = len(a)
    idx = np.arange(d)
    ranks = []
    for values in (a, b):
        order = np.lexsort((idx, -values))
        r = np.empty(d, dtype=int)
        r[order] = idx + 1
        ranks.append(r)
    x, y = ranks
    common = (x <= 20) & (y <= 20)
    union = (x <= 20) | (y <= 20)
    # Consensus first, then sum of the two full-list ranks, then FIT schema index.
    order = np.lexsort((idx, x+y, (~common).astype(int)))
    chosen = order[union[order]][:15]
    if len(np.unique(chosen)) != 15:
        raise RuntimeError("invalid mask")
    return chosen.tolist(), {
        "rf_importance": a.tolist(), "xgb_importance": b.tolist(),
        "rf_ranks": x.tolist(), "xgb_ranks": y.tolist(),
        "common_top20": idx[common].tolist(), "union_top20": idx[union].tolist(),
        "ordered_mask": chosen.tolist(), "canonical_set": np.sort(chosen).tolist(),
        "zero_both_chosen": int(np.sum((a[chosen] == 0) & (b[chosen] == 0))),
    }


def select(X, y, fit_event, seed=42):
    """Returns (ordered_indices, details). fit_event(id, thunk) must return thunk()."""
    if seed not in (42, 1024, 2025):
        raise ValueError("DEC-149 locks seeds 42, 1024, and 2025")
    t0 = perf_counter()
    from sklearn.ensemble import RandomForestClassifier
    import sklearn
    import shap
    import xgboost as xgb
    X = np.asarray(X, dtype=np.float32, order="C")
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] < 20 or y.shape != (X.shape[0],):
        raise ValueError("FIT input shape")
    if not np.isfinite(X).all() or not np.array_equal(np.unique(y), [0,1]):
        raise ValueError("finite FIT matrix with labels 0/1 required")
    n, d = X.shape
    y = y.astype(np.int32)
    pos = [np.flatnonzero(y == i) for i in (0,1)]
    # At most 400 FIT explanations; lower count symmetrically for limited classes.
    k = min(200, len(pos[0]), len(pos[1]))
    rng = np.random.default_rng(seed)
    sample = np.concatenate([rng.choice(row, k, replace=False) for row in pos])
    rows = X[sample]
    if not np.array_equal(np.bincount(y[sample]), [k,k]) or len(np.unique(sample)) != 2*k:
        raise RuntimeError("explanation sample unbalanced")
    rf_params = dict(n_estimators=300, max_depth=None, min_samples_split=10,
                     min_samples_leaf=4, max_features="sqrt", random_state=seed, n_jobs=1)
    xgb_params = dict(objective="multi:softprob", num_class=2, eval_metric="mlogloss",
                      learning_rate=0.1, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", seed=seed, nthread=1)
    t1 = perf_counter()
    rf = fit_event("SHAP_RF300", lambda: RandomForestClassifier(**rf_params).fit(X, y))
    t2 = perf_counter()
    explainer = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent",
                                   model_output="raw")
    raw = explainer.shap_values(rows, approximate=False, check_additivity=True)
    phi = np.stack(raw, axis=-1) if isinstance(raw,list) else np.asarray(raw)
    if phi.shape != (2*k, d, 2):
        raise RuntimeError("unexpected RF SHAP layout: %r" % (phi.shape,))
    proba = rf.predict_proba(rows)
    recon = np.sum(phi, axis=1, dtype=np.float64) + np.asarray(explainer.expected_value)
    np.testing.assert_allclose(recon, proba, rtol=1e-5, atol=1e-6)
    rf_err = float(np.abs(recon - proba).max())
    a = np.mean(np.abs(phi), axis=(0,2), dtype=np.float64)
    del rf, explainer, raw, phi
    t3 = perf_counter()
    train = xgb.DMatrix(X, label=y, nthread=1)
    test = xgb.DMatrix(rows, nthread=1)
    t4 = perf_counter()
    booster = fit_event("SHAP_XGB300", lambda: xgb.train(xgb_params, train, num_boost_round=300))
    t5 = perf_counter()
    contrib = booster.predict(test, pred_contribs=True, approx_contribs=False, strict_shape=True)
    if contrib.shape != (2*k, 2, d+1):
        raise RuntimeError("unexpected XGB contribution layout: %r" % (contrib.shape,))
    margin = booster.predict(test, output_margin=True, strict_shape=True)
    recon = contrib.sum(axis=2, dtype=np.float64)
    np.testing.assert_allclose(recon, margin, rtol=1e-4, atol=1e-4)
    xgb_err = float(np.abs(recon - margin).max())
    b = np.mean(np.abs(contrib[:,:,:-1]), axis=(0,1), dtype=np.float64)
    t6 = perf_counter()
    chosen, audit = _rank15(a, b)
    audit.update({
        "algorithm": "RF-XGB-TreeSHAP-C20Rank15-v1", "native_15": False,
        "doi": "10.1109/ACCESS.2026.3703481", "selector_seed": int(seed),
        "versions": dict(sklearn=sklearn.__version__, shap=shap.__version__,
                         xgboost=xgb.__version__, numpy=np.__version__),
        "fit_shape": [int(n),int(d)], "fit_classes": [len(u) for u in pos],
        "explain_n_per_class": int(k), "explain_rows_without_replacement": True,
        "fit_explain_index_sha256": hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest(),
        "rf_params": rf_params, "xgb_params": xgb_params, "num_boost_round": 300,
        "upstream_calls": 2, "rf_trees": 300, "xgb_trees": 600,
        "rf_recon_max_abs": rf_err, "xgb_recon_max_abs": xgb_err,
        "timings_s": dict(setup=t1-t0, rf_fit_incl_ledger=t2-t1, rf_explain_check=t3-t2,
                          xgb_matrix=t4-t3, xgb_fit_incl_ledger=t5-t4, xgb_explain_check=t6-t5,
                          selector_total=perf_counter()-t0),
    })
    return chosen, audit

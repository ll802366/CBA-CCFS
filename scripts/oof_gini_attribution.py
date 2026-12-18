"""Class-balanced out-of-fold Gini separation and tree-routing primitives for CBA-CCFS."""

import numpy as np
from scipy.stats import rankdata

SCOPES = ("R38_F0", "R38_F1", "R38_F2", "R38_T2")
SEEDS = (42, 1024, 2025)
ARMS = ("G", "H", "T")
NO_GAIN = "NO_INDEPENDENT_TAIL_KERNEL_GAIN"


def _classes(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.ndim != 1 or scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores aligned with a binary label vector")
    benign = y == 0
    n0, n1 = int(benign.sum()), int(np.count_nonzero(y == 1))
    if not n0 or not n1 or n0 + n1 != len(y):
        raise ValueError("Each OOF fold requires both binary classes")
    return benign, n0, n1, scores[benign]


def _weight_diagnostics(w, benign):
    n = w[benign]
    sum_neg, sum_pos = float(n.sum()), float(w[~benign].sum())
    if abs(sum_neg - .5) > 1e-12 or abs(sum_pos - .5) > 1e-12 or abs(w.sum() - 1) > 1e-12:
        raise ArithmeticError("OOF weight mass drift")
    kish = float(sum_neg**2 / np.sum(n**2))
    return dict(kish_benign=kish, kish_benign_ratio=kish / len(n), sum_pos=sum_pos, sum_neg=sum_neg)


def weights_G(y, scores):
    benign, n0, n1, _ = _classes(y, scores)
    w = np.where(benign, .5 / n0, .5 / n1)
    return w, _weight_diagnostics(w, benign)


def weights_H(y, scores, alpha=.01):
    benign, n0, n1, neg_scores = _classes(y, scores)
    q = min(float(n0), max(1., alpha * n0))
    vals, counts = np.unique(neg_scores, return_counts=True)
    vals, counts = vals[::-1], counts[::-1]
    cum = np.cumsum(counts)
    boundary = int(np.searchsorted(cum, q, side="left"))
    size = int(counts[boundary])
    frac = (q - (int(cum[boundary]) - size)) / size
    value = vals[boundary]
    u = np.where(neg_scores > value, 1., np.where(neg_scores == value, frac, 0.))
    w = np.full(len(benign), .5 / n1)
    w[benign] = .5 / n0 if len(vals) == 1 else .5 * u / q
    return w, _weight_diagnostics(w, benign) | dict(
        q_target=q, n_distinct_benign=len(vals), boundary_val=float(value),
        boundary_tie_block_size=size, boundary_frac=frac, all_benign_equal=len(vals) == 1,
        nonzero_benign_count=int(np.count_nonzero(u)),
    )


def weights_T(y, scores, alpha=.01):
    benign, n0, n1, neg_scores = _classes(y, scores)
    ranks = rankdata(neg_scores, method="average")
    exceedance = (n0 - ranks + .5) / n0
    dual = 1. / np.maximum(exceedance, alpha)
    w = np.full(len(benign), .5 / n1)
    w[benign] = .5 * dual / dual.sum()
    # These diagnostics use shares of benign weight, with a fractional last row.
    ordered = np.sort(w[benign])[::-1]
    mass = {}
    for pct in (1, 5):
        full, remainder = divmod(n0 * pct, 100)
        mass[f"top{pct}_benign_mass"] = float(2 * (ordered[:full].sum() + remainder / 100 * ordered[full]))
    return w, _weight_diagnostics(w, benign) | mass


def split_gains_with_diag(leaf_ids, w_pos, w_neg, left, right, is_leaf):
    pos = np.bincount(leaf_ids, weights=w_pos, minlength=len(left))
    neg = np.bincount(leaf_ids, weights=w_neg, minlength=len(left))
    gains = np.zeros(len(left))
    order, stack = [], [0]
    while stack:
        node = stack.pop()
        if not is_leaf[node]:
            order.append(node)
            stack.extend((int(left[node]), int(right[node])))
    zero = 0
    for node in reversed(order):
        l, r = left[node], right[node]
        lp, ln, rp, rn = pos[l], neg[l], pos[r], neg[r]
        wl, wr = lp + ln, rp + rn
        pos[node], neg[node] = lp + rp, ln + rn
        if wl > 0 and wr > 0:
            gains[node] = 2.0 * (lp * rn - rp * ln) ** 2 / ((wl + wr) * wl * wr)
        else:
            zero += 1
    return gains, dict(zero_weight_nodes=zero, total_internal_nodes=len(order))


def route_hgb(predictor, binned, missing_bin):
    nodes = predictor.nodes
    leaves = np.zeros(len(binned), dtype=np.intp)
    rows = np.arange(len(binned))
    while len(rows):
        rows = rows[nodes["is_leaf"][leaves[rows]] == 0]
        current = nodes[leaves[rows]]
        values = binned[rows, current["feature_idx"]]
        missing = values == missing_bin
        go_left = np.where(missing, current["missing_go_to_left"], values <= current["bin_threshold"])
        cats = (current["is_categorical"] != 0) & ~missing
        if cats.any():
            codes = values[cats].astype(np.uint32)
            words = predictor.binned_left_cat_bitsets[current["bitset_idx"][cats], codes // 32]
            go_left[cats] = (words >> (codes % 32)) & 1
        leaves[rows] = np.where(go_left, current["left"], current["right"])
    return leaves


def hgb_leaf_routes(model, X):
    binned = model._bin_mapper.transform(X)
    missing = model._bin_mapper.missing_values_bin_idx_
    return [route_hgb(tree, binned, missing).astype(np.int32) for (tree,) in model._predictors]


def _route_diag(zero, total, active=0, trees=0):
    return dict(zero_weight_nodes=zero, total_internal_nodes=total,
                zero_weight_node_frac=zero / total if total else 0.,
                active_hgb_trees=active, total_hgb_trees=trees)


def route_rf_with_weights(model, X, y, weights, *, leaves=None, out=None):
    positive, negative = np.where(y == 1, weights, 0.), np.where(y == 0, weights, 0.)
    leaves = model.apply(X) if leaves is None else leaves
    out = np.zeros(X.shape[1]) if out is None else out
    zero = total = 0
    for t, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        leaf = tree.children_left == -1
        gain, diag = split_gains_with_diag(
            leaves[:, t], positive, negative, tree.children_left, tree.children_right, leaf)
        np.add.at(out, tree.feature[~leaf], gain[~leaf] / len(model.estimators_))
        zero += diag["zero_weight_nodes"]
        total += diag["total_internal_nodes"]
    return out, _route_diag(zero, total)


def route_hgb_with_weights(model, X, y, weights, *, leaves=None, out=None):
    positive, negative = np.where(y == 1, weights, 0.), np.where(y == 0, weights, 0.)
    leaves = hgb_leaf_routes(model, X) if leaves is None else leaves
    out = np.zeros(X.shape[1]) if out is None else out
    zero = total = active = 0
    for (tree,), ids in zip(model._predictors, leaves, strict=True):
        nodes = tree.nodes
        values = nodes["value"][ids]
        mean = float(np.dot(weights, values))
        omega = float(np.sqrt(max(0.0, float(np.dot(weights, (values - mean) ** 2)))))
        leaf = nodes["is_leaf"] != 0
        gain, diag = split_gains_with_diag(ids, positive, negative, nodes["left"], nodes["right"], leaf)
        zero += diag["zero_weight_nodes"]
        total += diag["total_internal_nodes"]
        if omega > 0:
            active += 1
            np.add.at(out, nodes["feature_idx"][~leaf], omega * gain[~leaf])
    return out, _route_diag(zero, total, active, len(model._predictors))


def simplex_normalize(vec):
    vec = np.asarray(vec, dtype=np.float64)
    total = vec.sum(axis=-1, keepdims=True)
    return np.divide(vec, total, out=np.zeros_like(vec), where=total > 0)


def minimax_orders(rf, hgb, clusters):
    minimum, total = np.minimum(rf, hgb), rf + hgb

    def column_key(j):
        return minimum[j], total[j], -j

    individual = sorted(range(len(rf)), key=column_key, reverse=True)
    ranked = []
    for cluster in clusters:
        a, b = sum(rf[j] for j in cluster), sum(hgb[j] for j in cluster)
        rep = max(cluster, key=column_key)
        ranked.append((min(a, b), a + b, -rep))
    representatives = [-neg_rep for _, _, neg_rep in sorted(ranked, reverse=True)]
    represented = set(representatives)
    return individual, representatives + [j for j in individual if j not in represented]


def evaluate_gate_s1_v2(unit_records):
    records = list(unit_records)
    expected = {(scope, seed) for scope in SCOPES for seed in SEEDS}
    if len(records) != len(expected) or {(r["scope"], r["seed"]) for r in records} != expected:
        raise ValueError("Gate-S1-V2 requires all twelve distinct scope/seed units")
    keys = ("T-G", "T-H")
    diffs = {key: [r["d15"][key] for r in records] for key in keys}
    if any(type(v) is not int or not 0 <= v <= 15 for values in diffs.values() for v in values):
        raise ValueError("Invalid Top-15 replacement count")
    global_mean = {key: sum(diffs[key]) / len(records) for key in keys}
    scope_mean = {scope: {key: sum(r["d15"][key] for r in records if r["scope"] == scope) / len(SEEDS)
                         for key in keys} for scope in SCOPES}
    maxima = {key: max(diffs[key]) for key in keys}
    return dict(triggered=max(maxima.values()) >= 1, global_mean=global_mean,
                per_scope_mean=scope_mean, max_by_comparison=maxima, max_single_unit_diff=max(maxima.values()))


def evaluate_verdict_v2(m):
    checks = {}

    def test(name, value, limit, op=">="):
        value, limit = float(value), float(limit)
        if not np.isfinite([value, limit]).all():
            raise ValueError(f"Nonfinite criterion {name}")
        passed = value >= limit if op == ">=" else value <= limit
        checks[name] = dict(passed=passed, value=value, threshold=limit, operator=op,
                            margin=value - limit if op == ">=" else limit - value)
        return passed

    a1 = test("1a_mean", m["unseen_tg"], .015)
    a2 = test("1a_wins", m["unseen_wins"], 12)
    b1 = test("1b_rf", m["rf_tg"], -.010)
    b2 = test("1b_hgb", m["hgb_tg"], -.010)
    c1 = test("1c_superiority", m["unseen_th"], .010)
    c2 = test("1c_noninferiority", m["unseen_th"], -.002)
    c3 = test("1c_sd", m["sd_t"], .85 * m["sd_h"], "<=")
    c4 = test("1c_kish", m["kish_t"], 5. * m["kish_h"])
    d1 = test("1d_known_pauc", m["known_tg"], -.025)
    d2 = test("1d_known_mcc", m["known_mcc_tg"], -.010)
    rf1 = test("2a_rf_mean", m["rf_tg"], .010)
    rf2 = test("2a_rf_wins", m["rf_wins"], 7)
    hgb1 = test("2a_hgb_mean", m["hgb_tg"], .010)
    hgb2 = test("2a_hgb_wins", m["hgb_wins"], 7)
    k1 = test("2b_known_pauc", m["known_tg"], .010)
    k2 = test("2b_known_mcc", m["known_mcc_tg"], .010)
    h1 = test("2c_noninferiority", m["unseen_tg"], -.005)
    h2 = test("2c_unseen_th", m["unseen_th"], .010)
    h3 = test("2c_known_th", m["known_th"], .010)
    groups = {
        "1a": a1 and a2, "1b": b1 and b2, "1c": c1 or (c2 and c3 and c4), "1d": d1 and d2,
        "2a": (rf1 and rf2) or (hgb1 and hgb2), "2b": k1 or k2, "2c": h1 and (h2 or h3),
    }
    strong = all(groups[x] for x in ("1a", "1b", "1c", "1d"))
    conditional = not strong and any(groups[x] for x in ("2a", "2b", "2c"))
    code = ("STRONG_TAIL_KERNEL_SUPPORT" if strong else "CONDITIONAL_OR_ARCH_DEPENDENT_SUPPORT"
            if conditional else NO_GAIN)
    return dict(code=code, criteria=checks, groups=groups,
                branches=dict(strong=strong, conditional=conditional, no_gain=not (strong or conditional)))

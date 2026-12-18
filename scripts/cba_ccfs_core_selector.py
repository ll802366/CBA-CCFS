"""Training-only CBA-CCFS feature selection: class-conditional clustering and sampling utilities."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from math import fsum, sqrt
from operator import index
from threading import RLock
from time import perf_counter
from typing import NamedTuple

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits


K_FOLDS = 2
R_PERM = 2
N_BLOCKS = 20
EPS_LOGIT = 1e-4
ALPHA_FLOOR = 0.005
RHO_CLONE = 0.90
MAX_TRAIN_ROWS = 60_000
MAX_EVAL_ROWS = 20_000
_PANEL_CAPS = (5_000, 1_000, 4_000)
_MODES = {"full", "static_1shot", "no_cluster_guard", "bulk_only"}
_PROBE_LOCK = RLock()


def _partition(clusters, width, guard):
    clusters = [sorted(map(index, cluster)) for cluster in clusters]
    members = sorted(j for cluster in clusters for j in cluster)
    if any(not cluster for cluster in clusters) or members != list(range(width)):
        raise ValueError("clusters must partition the loss vector indices")
    group_of = np.empty(width, dtype=np.intp)
    caps = []
    for group, members in enumerate(clusters):
        group_of[members] = group
        caps.append(len(members) - int(guard and len(members) > 1))
    return clusters, group_of.tolist(), caps


def solve_minimax_partition_deletion(
    a, b, clusters, r_del, enforce_cluster_guard=True, zero_tiebreak: np.ndarray | None = None,
):
    """Return sorted local indices minimizing (maximum loss, total loss, indices).

    Breakpoint greedy and one-swap refinement provide an incumbent. An exact
    branch-and-bound also covers unsupported discrete minimax optima.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (a.ndim != 1 or a.shape != b.shape or not np.isfinite([a, b]).all()
            or np.any(a < 0) or np.any(b < 0)):
        raise ValueError("a and b must be matching finite nonnegative loss vectors")
    r_del = index(r_del)
    clusters, group_of, caps = _partition(clusters, len(a), enforce_cluster_guard)
    if not 0 <= r_del <= sum(caps):
        raise ValueError("r_del exceeds partition capacity or is negative")
    if not r_del:
        return []

    if zero_tiebreak is None:
        def zero_key(j):
            return j
    else:
        zero_tiebreak = np.asarray(zero_tiebreak, dtype=float)
        if zero_tiebreak.shape != a.shape or not np.isfinite(zero_tiebreak).all():
            raise ValueError("zero_tiebreak must match the loss vectors and be finite")

        def zero_key(j):
            return float(zero_tiebreak[j]), j

    # Fix the eligible joint zeros before optimizing over positive losses.
    joint_zero = (a == 0) & (b == 0)
    zeros = sorted((j for members, cap in zip(clusters, caps)
                    for j in sorted((j for j in members if joint_zero[j]), key=zero_key)[:cap]),
                   key=zero_key)
    if len(zeros) >= r_del:
        return sorted(zeros[:r_del])
    for j in zeros:
        caps[group_of[j]] -= 1
    free = np.flatnonzero(~joint_zero).tolist()

    def objective(members):
        members = tuple(sorted(members))
        cost_a = fsum(a[j] for j in members)
        cost_b = fsum(b[j] for j in members)
        return max(cost_a, cost_b), cost_a + cost_b, members

    free_array = np.asarray(free)
    left, right = np.triu_indices(len(free), k=1)
    first, second = free_array[left], free_array[right]
    slope = a - b
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = (b[second] - b[first]) / (slope[first] - slope[second])
    thetas = np.unique(np.r_[0.0, crossings[(crossings > 0) & (crossings < 1)], 1.0])
    weights = thetas[:, None] * a + (1.0 - thetas[:, None]) * b
    eligible_weights = weights.copy()
    eligible_weights[:, joint_zero] = np.inf
    rows = np.arange(len(thetas))
    for members, cap in zip(clusters, caps):
        if not cap:
            eligible_weights[:, members] = np.inf
        elif cap < sum(not joint_zero[j] for j in members):
            # Among positive-loss members, exclude the largest weight,
            # breaking a tie by excluding the highest index.
            descending = np.asarray([j for j in reversed(members) if not joint_zero[j]])
            excluded = descending[np.argmax(weights[:, descending], axis=1)]
            eligible_weights[rows, excluded] = np.inf
    choices = np.argsort(eligible_weights, axis=1, kind="stable")[:, :r_del - len(zeros)]
    dual = eligible_weights[rows[:, None], choices].sum(axis=1)
    theta = float(thetas[np.argmax(dual)])
    best = min(objective((*zeros, *choice)) for choice in choices)

    while True:
        current = {j for j in best[2] if not joint_zero[j]}
        counts = np.bincount([group_of[j] for j in current], minlength=len(caps))
        outside = [j for j in free if j not in current]
        refined = best
        for old in sorted(current):
            for new in outside:
                group = group_of[new]
                if group == group_of[old] or counts[group] < caps[group]:
                    refined = min(refined, objective((*zeros, *((current - {old}) | {new}))))
        if refined == best:
            break
        best = refined

    weighted = theta * a + (1.0 - theta) * b
    orders = [sorted(free, key=values.__getitem__) for values in (a, b, weighted)]
    # Allow for rounding in the mixed-cost lower bound. The separate cost
    # bounds use the same correctly rounded summation as the objective.
    rounding = 8 * np.finfo(float).eps * r_del * max(a.max(), b.max())
    branch_order = sorted(free, key=lambda j: (-abs(a[j] - b[j]), j))
    stack = [(tuple(zeros), set(free), caps, r_del - len(zeros))]
    while stack:
        chosen, remaining, capacities, need = stack.pop()
        if need == 0:
            best = min(best, objective(chosen))
            continue
        if len(remaining) < need:
            continue
        if len(remaining) == need:
            counts = np.bincount([group_of[j] for j in remaining], minlength=len(caps))
            if np.all(counts <= capacities):
                best = min(best, objective((*chosen, *remaining)))
            continue

        def greedy(order):
            available = capacities.copy()
            selection = list(chosen)
            for j in order:
                group = group_of[j]
                if j in remaining and available[group]:
                    selection.append(j)
                    available[group] -= 1
                    if len(selection) == r_del:
                        return selection
            return None

        low_a = greedy(orders[0])
        if low_a is None:
            continue
        low_b, low_mix = greedy(orders[1]), greedy(orders[2])
        bound_a = fsum(a[j] for j in low_a)
        bound_b = fsum(b[j] for j in low_b)
        bound = max(bound_a, bound_b, fsum(weighted[j] for j in low_mix) - rounding)
        if bound > best[0] or (bound == best[0] and bound_a + bound_b > best[1]):
            continue
        best = min(best, objective(low_a), objective(low_b), objective(low_mix))
        if max(bound_a, bound_b) == best[0] and bound_a + bound_b == best[1]:
            lex = greedy(free)
            if tuple(sorted(lex)) >= best[2]:
                continue
        j = next(j for j in branch_order if j in remaining and capacities[group_of[j]])
        remaining = remaining - {j}
        stack.append((chosen, remaining, capacities, need))
        include = capacities.copy()
        include[group_of[j]] -= 1
        stack.append(((*chosen, j), remaining, include, need - 1))
    return list(best[2])


def _row_groups(group_ids, rows, n_rows, name):
    if group_ids is None:
        return None
    ids = np.asarray(group_ids)
    if ids.ndim != 1 or len(ids) not in (n_rows, len(rows)):
        raise ValueError(f"{name} must have one ID per FIT row or per row of its class")
    domain_ids = ids[rows] if len(ids) == n_rows else ids
    return np.unique(domain_ids, return_inverse=True)[1]


def _members(groups):
    order = np.argsort(groups, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)


def _balanced_groups(groups, size, bins, rng):
    if groups is None:
        result = np.empty(size, dtype=np.intp)
        result[rng.permutation(size)] = np.arange(size) % bins
        return result
    members = _members(groups)
    order = sorted(rng.permutation(len(members)), key=lambda j: -len(members[j]))
    totals = np.zeros(bins, dtype=np.intp)
    result = np.empty(size, dtype=np.intp)
    for j in order:
        bucket = int(totals.argmin())
        result[members[j]] = bucket
        totals[bucket] += len(members[j])
    return result


def _stratified_attacks(groups, size, bins, rng):
    members = [np.arange(size)] if groups is None else _members(groups)
    if bins == K_FOLDS and any(len(group) < K_FOLDS for group in members):
        members = [np.arange(size)]
    result = np.empty(size, dtype=np.intp)
    offset = 0
    for group in members:
        result[rng.permutation(group)] = (np.arange(len(group)) + offset) % bins
        offset = (offset + len(group)) % bins
    return result


def _training_rows(train, y, benign_by_row, attack_by_row, rng):
    MIN_CLASS_TARGET = 5_000
    labels = y[train]
    neg, pos = train[labels == 0], train[labels == 1]
    n_neg, n_pos = len(neg), len(pos)
    n_attack_groups = None if attack_by_row is None else int(np.unique(attack_by_row[pos]).size)
    if len(train) <= MAX_TRAIN_ROWS:
        return train, None, dict(
            n_train_rows=len(train), n_train_neg=n_neg, n_train_pos=n_pos,
            n_unsampled_neg=n_neg, n_unsampled_pos=n_pos,
            w_neg_sum=float(n_neg), w_pos_sum=float(n_pos), prior_ratio_err=0.0,
            min_weight=1.0, max_weight=1.0, benign_whole_closure_fallback=False,
            n_benign_closures_sampled=None if benign_by_row is None else int(np.unique(benign_by_row[neg]).size),
            n_attack_groups_in_train=n_attack_groups, n_attack_groups_sampled=n_attack_groups,
            n_benign_closures_split=0 if benign_by_row is not None else None, subsampled=False,
        )

    assert n_neg > 0 and n_pos > 0
    f_min = min(MIN_CLASS_TARGET, MAX_TRAIN_ROWS // 4)
    neg_floor, pos_floor = min(n_neg, f_min), min(n_pos, f_min)
    q_neg_nat = round(MAX_TRAIN_ROWS * n_neg / (n_neg + n_pos))
    q_pos_nat = MAX_TRAIN_ROWS - q_neg_nat
    if q_neg_nat < neg_floor:
        q_neg, q_pos = neg_floor, min(n_pos, MAX_TRAIN_ROWS - neg_floor)
    elif q_pos_nat < pos_floor:
        q_neg, q_pos = min(n_neg, MAX_TRAIN_ROWS - pos_floor), pos_floor
    else:
        q_neg, q_pos = q_neg_nat, q_pos_nat

    fallback = False
    if n_neg <= q_neg:
        sampled_neg = neg
    elif benign_by_row is None:
        sampled_neg = rng.choice(neg, size=q_neg, replace=False)
    else:
        closures = _members(benign_by_row[neg])
        chosen, unselected = [], []
        remaining = q_neg
        for j in rng.permutation(len(closures)):
            closure = closures[j]
            if len(closure) <= remaining:
                chosen.append(closure)
                remaining -= len(closure)
            else:
                unselected.append(closure)
        if not chosen:
            smallest = min(closures, key=len)
            if neg_floor <= len(smallest) <= MAX_TRAIN_ROWS - pos_floor:
                chosen.append(smallest)
            else:
                # All closures exceed q_neg, which itself meets neg_floor.
                fallback = True
        elif q_neg - remaining < neg_floor:
            smallest = min(unselected, key=len)
            if neg_floor <= q_neg - remaining + len(smallest) <= MAX_TRAIN_ROWS - pos_floor:
                chosen.append(smallest)
            else:
                fallback = True
        sampled_neg = (rng.choice(neg, size=q_neg, replace=False) if fallback
                       else neg[np.concatenate(chosen)])

    q_pos = min(n_pos, MAX_TRAIN_ROWS - len(sampled_neg))
    if n_pos <= q_pos:
        sampled_pos, pos_raw_w = pos, np.ones(n_pos, dtype=float)
    elif attack_by_row is None:
        sampled_pos = rng.choice(pos, size=q_pos, replace=False)
        pos_raw_w = np.full(q_pos, n_pos / q_pos, dtype=float)
    else:
        sampled_pos, pos_raw_w = _sample_strata(pos, attack_by_row[pos], q_pos, rng)

    neg_raw_w = np.full(len(sampled_neg), n_neg / len(sampled_neg), dtype=float)
    rows = np.concatenate((sampled_neg, sampled_pos))
    order = np.argsort(rows)
    rows = rows[order]
    raw_w = np.concatenate((neg_raw_w, pos_raw_w))[order]
    weights = raw_w * (len(rows) / raw_w.sum())

    assert len(rows) <= MAX_TRAIN_ROWS
    assert len(sampled_neg) >= neg_floor
    assert len(sampled_pos) >= pos_floor
    is_neg = y[rows] == 0
    w_neg_sum = float(weights[is_neg].sum())
    w_pos_sum = float(weights[~is_neg].sum())
    prior_ratio_err = abs((w_neg_sum / w_pos_sum) / (n_neg / n_pos) - 1.0)
    assert prior_ratio_err <= 1e-9
    n_benign_closures, n_split = None, None
    if benign_by_row is not None:
        train_groups, train_counts = np.unique(benign_by_row[neg], return_counts=True)
        groups, counts = np.unique(benign_by_row[sampled_neg], return_counts=True)
        n_benign_closures = len(groups)
        n_split = int(np.count_nonzero(counts != train_counts[np.searchsorted(train_groups, groups)]))
        assert fallback or n_split == 0
    n_attack_sampled = None if attack_by_row is None else int(np.unique(attack_by_row[sampled_pos]).size)
    if n_attack_groups is not None and n_attack_groups <= q_pos:
        assert n_attack_sampled == n_attack_groups

    return rows, weights, dict(
        n_train_rows=len(rows), n_train_neg=len(sampled_neg), n_train_pos=len(sampled_pos),
        n_unsampled_neg=n_neg, n_unsampled_pos=n_pos, w_neg_sum=w_neg_sum, w_pos_sum=w_pos_sum,
        prior_ratio_err=prior_ratio_err, min_weight=float(weights.min()), max_weight=float(weights.max()),
        benign_whole_closure_fallback=fallback, n_benign_closures_sampled=n_benign_closures,
        n_attack_groups_in_train=n_attack_groups, n_attack_groups_sampled=n_attack_sampled,
        n_benign_closures_split=n_split, subsampled=True,
    )


def _clone_similarity(X, labels):
    correlations = []
    for label in (0, 1):
        domain = X[labels == label]
        if len(domain) < 3:
            correlations.append(np.eye(X.shape[1]))
            continue
        ranks = rankdata(domain, method="average", axis=0)
        ranks -= ranks.mean(axis=0)
        scale = ranks.std(axis=0)
        np.divide(ranks, scale, out=ranks, where=scale > 0)
        correlations.append(np.clip(ranks.T @ ranks / len(domain), -1.0, 1.0))
    a, b = correlations
    similarity = np.where(a * b > 0, np.minimum(abs(a), abs(b)), 0.0)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def _clusters(similarity, width):
    if similarity is None:
        return [[j] for j in range(width)]
    # Visit canonical columns in ascending order and admit a column to the first
    # cluster to which it has a complete linkage.
    groups = []
    for j in range(width):
        for cluster in groups:
            if np.all(similarity[j, cluster] >= RHO_CLONE):
                cluster.append(j)
                break
        else:
            groups.append([j])
    return groups


def _tail_pauc(pos, neg):
    """Normalize partial area by alpha, charging ties to the FPR budget."""
    spent = len(neg) - np.searchsorted(np.sort(neg), pos, side="left")
    return float(np.maximum(0.0, 1.0 - spent / (0.01 * len(neg))).mean())


def _risk(z, neg, pos, benign, attacks):
    zn, zp = z[neg], z[pos]
    tail = zn >= np.quantile(zn, 0.95)
    neg_units = zn
    if benign is not None and int(benign.max()) + 1 >= 200:
        neg_units = np.full(int(benign.max()) + 1, -np.inf)
        np.maximum.at(neg_units, benign, zn)
    wall = np.quantile(neg_units, 0.99)
    hard = zp <= wall
    q25, q75 = np.quantile(zn, [0.25, 0.75])
    s_n = max(1.0, float(q75 - q25))
    s_p = max(1.0, float(zp.std()))
    weights = np.empty(len(z))
    weights[neg] = 0.5 / len(neg)
    if attacks is not None and attacks.max() > 0:
        wp = 1.0 / np.sqrt(np.bincount(attacks)[attacks])
        weights[pos] = 0.5 * wp / wp.sum()
    else:
        weights[pos] = 0.5 / len(pos)
    tail_by_row, hard_by_row = np.zeros(len(z), dtype=bool), np.zeros(len(z), dtype=bool)
    tail_by_row[neg], hard_by_row[pos] = tail, hard
    return weights, tail_by_row, hard_by_row, (wall, s_n, s_p)


def _sample_strata(rows, strata, cap, rng):
    if len(rows) <= cap:
        return rows, np.ones(len(rows))
    members = _members(strata)
    if len(members) > cap:
        # Pool when the cap cannot support at least one draw per stratum.
        members = [np.arange(len(rows))]
    sizes = np.array([len(group) for group in members])
    ideal = (sizes - 1) * ((cap - len(members)) / (sizes.sum() - len(members)))
    quota = 1 + ideal.astype(np.intp)
    extra = cap - quota.sum()
    remainder_order = np.argsort(quota - 1 - ideal, kind="stable")
    quota[remainder_order[:extra]] += 1
    chosen = np.concatenate([rng.choice(group, count, replace=False)
                             for group, count in zip(members, quota)])
    inverse_prob = np.repeat(sizes / quota, quota)
    order = np.argsort(chosen)
    return rows[chosen[order]], inverse_prob[order]


def _evaluation_panel(test, y, tail, hard, blocks, attack_by_row, rng):
    if len(y) <= MAX_EVAL_ROWS:
        return test, np.ones(len(test))
    neg, pos = test[y[test] == 0], test[y[test] == 1]
    tail_rows, bulk_rows = neg[tail[neg]], neg[~tail[neg]]
    parts = [_sample_strata(tail_rows, np.zeros(len(tail_rows)), _PANEL_CAPS[0], rng),
             _sample_strata(bulk_rows, blocks[bulk_rows], _PANEL_CAPS[1], rng),
             _sample_strata(pos, 2 * attack_by_row[pos] + hard[pos], _PANEL_CAPS[2], rng)]
    rows = np.concatenate([part[0] for part in parts])
    inverse = np.concatenate([part[1] for part in parts])
    order = np.argsort(rows)
    return rows[order], inverse[order]


def _hgb_split_gains(model, width):
    gains = np.zeros(width)
    for iteration in model._predictors:
        for tree in iteration:
            nodes = tree.nodes[tree.nodes["is_leaf"] == 0]
            np.add.at(gains, nodes["feature_idx"], np.maximum(nodes["gain"], 0.0))
    return gains


class _Probe(NamedTuple):
    losses: np.ndarray
    raw_mu: np.ndarray
    pauc: tuple
    fusion: np.ndarray
    fits: int
    calls: int
    fold_sampling_audit: list


def _permutation_contributions(
    X, y, z, blocks, test, panel, weights, model, seed, stage, fold, bulk, wall_scales,
):
    x_panel = X[panel]
    scratch = x_panel.copy()
    direction = 1.0 - 2.0 * y[panel]
    if bulk:
        def phi(logits):
            return direction * logits
    else:
        wall, s_n, s_p = wall_scales
        scale = np.where(direction > 0, s_n, s_p)

        def phi(logits):
            return (scale * np.logaddexp(0.0, direction * (logits - wall) / scale)
                    + ALPHA_FLOOR * direction * logits)

    base_pot = phi(z[panel])
    panel_blocks = blocks[panel]
    positions = np.searchsorted(test, panel)
    contributions = np.empty((X.shape[1], N_BLOCKS))
    # OpenMP settings may be local to the calling thread on Windows.
    with threadpool_limits(limits=1, user_api="openmp"):
        for j in range(X.shape[1]):
            rng = np.random.default_rng([seed, stage, fold, j, 2])
            perm_pot = np.zeros(len(panel))
            for _ in range(R_PERM):
                # Sampled recipients use donors from the full held-out fold,
                # keeping the permutation independent of panel inclusion.
                donors = test[rng.permutation(len(test))[positions]]
                scratch[:, j] = X[donors, j]
                predicted = model.predict_proba(scratch)[:, 1]
                perm_z = logit(np.clip(predicted, EPS_LOGIT, 1.0 - EPS_LOGIT))
                perm_pot += phi(perm_z)
            scratch[:, j] = x_panel[:, j]
            delta = (perm_pot / R_PERM - base_pot) * weights
            contributions[j] = np.bincount(panel_blocks, delta, minlength=N_BLOCKS)
    return contributions


def _probe(X, y, neg, pos, benign, attacks, folds, blocks, stage, seed, bulk, n_jobs):
    width = X.shape[1]
    scores = np.empty((2, len(y)))
    importance = np.zeros((2, width))
    fits = calls = 0
    fitted, fold_sampling_audit = [], []
    benign_by_row = None
    if benign is not None:
        benign_by_row = np.empty(len(y), dtype=np.intp)
        benign_by_row[neg] = benign
    attack_by_row = np.zeros(len(y), dtype=np.intp)
    if attacks is not None:
        attack_by_row[pos] = attacks

    for fold in range(K_FOLDS):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        state = seed + 100 * stage + fold
        if state >= 2**32:
            raise ValueError("seed plus the specified stage and fold offset exceeds the RF seed range")
        train, weights, audit = _training_rows(
            train, y, benign_by_row, attack_by_row, np.random.default_rng([seed, stage, fold, 0]),
        )
        fold_sampling_audit.append(audit)
        rf = RandomForestClassifier(n_estimators=50, max_features=0.5, max_depth=16,
                                    min_samples_leaf=2, random_state=state, n_jobs=n_jobs)
        hgb = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=31,
                                            learning_rate=0.1, early_stopping=False,
                                            random_state=state)
        x_train, x_test = X[train], X[test]
        rf.fit(x_train, y[train], sample_weight=weights)
        rf.n_jobs = 1
        hgb.fit(x_train, y[train], sample_weight=weights)
        importance[0] += rf.feature_importances_
        importance[1] += _hgb_split_gains(hgb, width)
        for m, model in enumerate((rf, hgb)):
            scores[m, test] = model.predict_proba(x_test)[:, 1]
            calls += 1
        fits += 2
        fitted.append((test, rf, hgb))

    pauc = tuple(_tail_pauc(p[pos], p[neg]) for p in scores)
    original = logit(np.clip(scores, EPS_LOGIT, 1.0 - EPS_LOGIT))
    contributions = np.zeros((2, width, N_BLOCKS))
    jobs = []
    for m, z in enumerate(original):
        weights, tail, hard, wall_scales = _risk(z, neg, pos, benign, attacks)
        for fold, fit in enumerate(fitted):
            test, model = fit[0], fit[m + 1]
            panel, correction = _evaluation_panel(
                test, y, tail, hard, blocks, attack_by_row,
                np.random.default_rng([seed, stage, fold, 1]),
            )
            jobs.append((m, (X, y, z, blocks, test, panel, weights[panel] * correction, model,
                             seed, stage, fold, bulk, wall_scales)))
    if len(y) > MAX_EVAL_ROWS:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(_permutation_contributions, *args) for _, args in jobs]
            for (m, _), future in zip(jobs, futures):
                contributions[m] += future.result()
    else:
        for m, args in jobs:
            contributions[m] += _permutation_contributions(*args)
    calls += len(jobs) * width * R_PERM

    # The blocks partition a sum, so the standard error of the sum is
    # sqrt(B) times the sample standard deviation of the block contributions.
    mu = contributions.sum(axis=2)
    se = contributions.std(axis=2, ddof=1) * sqrt(N_BLOCKS)
    pos_mu = np.maximum(0.0, mu)
    losses = pos_mu * (pos_mu * pos_mu) / (pos_mu * pos_mu + se * se + 1e-24)
    losses /= losses.sum(axis=1, keepdims=True) + 1e-12
    totals = importance.sum(axis=1, keepdims=True)
    np.divide(importance, totals, out=importance, where=totals > 0)
    fusion = np.minimum(importance[0], importance[1])
    losses.setflags(write=False)
    mu.setflags(write=False)
    fusion.setflags(write=False)
    return _Probe(losses, mu, pauc, fusion, fits, calls, fold_sampling_audit)


def _signature(X, y, benign, attacks):
    digest = blake2b(digest_size=24)
    for array in (X, y, benign, attacks):
        if array is None:
            digest.update(b"None")
        else:
            digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.digest()


def _schedule(width, target, mode):
    if mode == "static_1shot":
        return [target]
    d1 = round(width ** (2 / 3) * target ** (1 / 3))
    d2 = round(width ** (1 / 3) * target ** (2 / 3))
    return sorted({d for d in (d1, d2, target) if target <= d < width}, reverse=True)


def select_tmpc_fs(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    k: int,
    *,
    benign_group_ids: np.ndarray | None = None,
    attack_group_ids: np.ndarray | None = None,
    seed: int = 42,
    mode: str = "full",
    n_jobs_rf: int = 12,
    probe_cache: dict | None = None,
) -> dict:
    """Select canonical FIT columns; Stage-0 fusion scores align with active columns.

    A shared cache keeps Stage-0 measurements for matching FIT inputs. Group
    ID vectors may cover all rows or just the rows of their respective class.
    """
    started = perf_counter()
    k, seed, n_jobs_rf = index(k), index(seed), index(n_jobs_rf)
    if mode not in _MODES or k < 0 or not 0 <= seed < 2**32 or not n_jobs_rf:
        raise ValueError("invalid mode, k, seed or RF worker count")
    X, y = np.asarray(X_fit), np.asarray(y_fit)
    if (X.ndim != 2 or y.shape != (len(X),) or not len(X)
            or X.dtype.kind not in "bifu" or not np.isfinite(X).all()
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("expected a finite real FIT matrix and a binary FIT label vector")
    y = y.astype(np.int8, copy=False)
    active = np.flatnonzero(np.max(X, axis=0) != np.min(X, axis=0))
    width, target = len(active), min(k, len(active))
    result = dict(selected_indices=active.tolist(), elimination_order=active.tolist(),
                  stage_history=[], total_probe_fits=0, total_predict_calls=0,
                  mode=mode, k=k, n_nonconstant=width, wall_s=0.0,
                  stage0_simplefusion_min_scores=[])
    if not width:
        result["wall_s"] = perf_counter() - started
        return result

    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if min(len(neg), len(pos)) < K_FOLDS:
        raise ValueError("two-fold OOF requires at least two members of each class")
    benign = _row_groups(benign_group_ids, neg, len(y), "benign_group_ids")
    attacks = _row_groups(attack_group_ids, pos, len(y), "attack_group_ids")
    if benign is not None and benign.max() == 0:
        raise ValueError("two-fold OOF requires at least two disjoint benign closures")
    folds, blocks = np.empty(len(y), dtype=np.intp), np.empty(len(y), dtype=np.intp)
    for scheme, bins, output in ((0, K_FOLDS, folds), (1, N_BLOCKS, blocks)):
        output[neg] = _balanced_groups(benign, len(neg), bins,
                                       np.random.default_rng([seed, scheme, 0]))
        output[pos] = _stratified_attacks(attacks, len(pos), bins,
                                           np.random.default_rng([seed, scheme, 1]))

    data = np.ascontiguousarray(X[:, active])
    signature = _signature(data, y, benign, attacks) if probe_cache is not None else None
    bulk = mode == "bulk_only"
    remaining = np.arange(width)
    eliminated = []
    targets = _schedule(width, target, mode)
    if not targets:
        targets = [target]  # Expose Stage-0 fusion when no deletion is needed.
    # Threadpool limits are process-wide. Serialize changes to them and to a
    # shared Stage-0 cache, while RF continues to use its requested fit workers.
    with _PROBE_LOCK, threadpool_limits(limits=1):
        similarity = None if mode == "no_cluster_guard" else _clone_similarity(data, y)
        for desired in targets:
            stage = len(result["stage_history"])
            if stage and desired >= len(remaining):
                continue
            stage_started = perf_counter()
            columns = active[remaining]
            d_in = len(columns)
            key = (tuple(columns.tolist()), "bulk" if bulk else "tail_margin", seed)
            cached = probe_cache.get(key) if stage == 0 and probe_cache is not None else None
            if cached is not None and cached[0] == signature:
                probe, fits, calls = cached[1], 0, 0
            else:
                panel = data if stage == 0 else np.ascontiguousarray(data[:, remaining])
                probe = _probe(panel, y, neg, pos, benign, attacks, folds, blocks,
                               stage, seed, bulk, n_jobs_rf)
                fits, calls = probe.fits, probe.calls
                if stage == 0 and probe_cache is not None:
                    probe_cache[key] = signature, probe
            if stage == 0:
                result["stage0_simplefusion_min_scores"] = probe.fusion.tolist()

            cluster_similarity = None if similarity is None else similarity[np.ix_(remaining, remaining)]
            groups = _clusters(cluster_similarity, d_in)
            a, b = probe.losses
            raw_sum = probe.raw_mu[0] + probe.raw_mu[1]
            protected_reps = set()
            if similarity is None:
                deleted = solve_minimax_partition_deletion(
                    a, b, groups, d_in - desired,
                    enforce_cluster_guard=False, zero_tiebreak=raw_sum,
                )
            else:
                combined = a + b
                siblings = []
                for group in groups:
                    if len(group) < 2:
                        continue
                    rep = max(group, key=lambda j: (float(combined[j]), float(raw_sum[j]), -j))
                    protected_reps.add(rep)
                    siblings.extend(j for j in group if j != rep)
                siblings.sort(key=lambda j: (float(combined[j]), float(raw_sum[j]), j))
                deleted = siblings[:d_in - target]

                def prune(candidates, count):
                    if not count:
                        return []
                    local = solve_minimax_partition_deletion(
                        a[candidates], b[candidates], _clusters(None, len(candidates)), count,
                        enforce_cluster_guard=False, zero_tiebreak=raw_sum[candidates],
                    )
                    return [candidates[j] for j in local]

                consolidated = set(deleted)
                singletons = [j for j in range(d_in) if j not in protected_reps and j not in consolidated]
                needed = max(0, d_in - desired - len(deleted))
                deleted.extend(prune(singletons, min(needed, len(singletons))))
                if mode == "static_1shot":
                    # Use the frozen Stage-0 scores if the budget requires
                    # pruning representatives after all singletons.
                    deleted.extend(prune(sorted(protected_reps), d_in - target - len(deleted)))
                deleted.sort()
            survivors = np.setdiff1d(np.arange(d_in), deleted, assume_unique=True)
            if mode != "static_1shot" and desired == target and len(survivors) > target:
                targets.append(target)

            loss_a, loss_b = fsum(a[j] for j in deleted), fsum(b[j] for j in deleted)
            eliminated.extend(columns[deleted].tolist())
            remaining = remaining[survivors]
            result["stage_history"].append(dict(
                stage=stage, d_in=d_in, d_out=len(remaining), n_pruned=len(deleted),
                n_clusters=len(groups), n_protected_clusters=len(protected_reps),
                rf_del_loss=loss_a, hgb_del_loss=loss_b, max_del_loss=max(loss_a, loss_b),
                stage_probe_fits=fits, stage_predict_calls=calls,
                stage_wall_s=perf_counter() - stage_started,
                rf_oof_pauc_1pct=probe.pauc[0], hgb_oof_pauc_1pct=probe.pauc[1],
                fold_sampling_audit=probe.fold_sampling_audit,
            ))
            result["total_probe_fits"] += fits
            result["total_predict_calls"] += calls

    result["selected_indices"] = active[remaining].tolist()
    result["elimination_order"] = eliminated + result["selected_indices"]
    result["wall_s"] = perf_counter() - started
    return result

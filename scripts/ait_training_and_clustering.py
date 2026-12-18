"""AIT-NDS v2 class-conditional clustering, out-of-fold tree routing, and CBA-CCFS selection."""

import sys

sys.dont_write_bytecode = True

import gc
import os
import time
import warnings

import numpy as np
from joblib import parallel_backend
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import ait_protocol_contract as c

PARITY_ARRAYS = ("global_rf", "global_hgb", "tail_rf", "tail_hgb")
SAMPLING_FIELDS = ("n_train_rows", "n_train_pos", "n_train_neg")


def correlations(legacy, X, y):
    domains = (np.flatnonzero(y == 0), np.flatnonzero(y == 1), None)
    result = []
    for rows in domains:
        ranks = legacy.exact_columnwise_rankdata(X, rows=rows)
        for column in ranks.T:
            column -= column.mean()
            scale = column.std()
            if scale > 0:
                column /= scale
            del column
        result.append(np.clip(ranks.T @ ranks / len(ranks), -1., 1.))
        del ranks
        gc.collect()
    return dict(zip(("R_0", "R_1", "R_all"), result, strict=True))


def cluster_matrices(corr):
    a, b, global_ = (corr[key] for key in ("R_0", "R_1", "R_all"))
    similarity = dict(C4=np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0.),
                      C1_Global=np.abs(global_), C2_BenignOnly=np.abs(a))
    for values in similarity.values():
        np.fill_diagonal(values, 1.)
    return similarity


def inversion_counts(a, b):
    pair = np.triu_indices(len(a), 1)
    x, y = a[pair], b[pair]
    return dict(opposite_sign_pairs=int(np.count_nonzero(x * y < 0)),
                strong_opposite_sign_pairs=int(np.count_nonzero(
                    (x * y < 0) & (np.minimum(np.abs(x), np.abs(y)) >= .90))))


def load_reference(source, scope, seed):
    path = c.upstream_path(source.history, scope, seed, "TLSG")
    meta, _, sha = c.read_checkpoint(path, keys=())
    c.require((meta["scope"], meta["seed"], meta["mode"], meta["kind"]) ==
              (scope, seed, source.mode, "TLSG"), f"DEC-107 TLSG identity drift: {path}")
    return meta, sha


def compare_probe(actual, historical):
    reference = historical["bundle"]
    for field in ("active_indices", "clusters"):
        c.require(actual[field] == reference[field], f"Homologous probe parity failed: {field}")
    c.require(actual["bed_folds"] == historical["bed_folds"], "Homologous probe parity failed: bed_folds")
    expected_sampling = reference["fold_sampling_audit"]
    sampled = actual["fold_sampling_audit"]
    c.require(len(sampled) == len(expected_sampling) == 2
              and all(all(x[key] == y[key] for key in SAMPLING_FIELDS)
                      for x, y in zip(sampled, expected_sampling, strict=True)),
              "Homologous probe parity failed: fold_sampling_audit")
    pairs = {key: (actual[key], reference[key]) for key in PARITY_ARRAYS}
    pairs.update({f"oof_pauc_1pct_{arch}": (actual["oof_pauc_1pct"][arch], reference["oof_pauc_1pct"][arch])
                  for arch in ("RF", "HGB")})
    diffs = {}
    for key, (x, y) in pairs.items():
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        c.require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(),
                  f"Homologous probe parity failed: {key} shape or finite values")
        diff = float(np.max(np.abs(x - y)))
        c.require(diff <= c.TOL, f"Homologous probe parity failed: {key} max_abs_diff={diff:.17g}")
        diffs[key] = diff
    return diffs


def grouped_folds(frozen, y, groups, seed):
    beds, inverse = np.unique(groups, return_inverse=True)
    folds = frozen._balanced_groups(inverse, len(inverse), 2, np.random.default_rng([seed, 0, 0]))
    for label in (0, 1):
        c.require(np.array_equal(np.unique(groups[y == label]), beds)
                  and set(np.unique(folds[y == label])) == {0, 1}, "AIT grouped OOF class support drift")
    mapping = {str(bed): np.unique(folds[inverse == j]).item() for j, bed in enumerate(beds)}
    benign, attack = (np.zeros(len(y), dtype=np.intp) for _ in range(2))
    benign[y == 0] = frozen._row_groups(groups[y == 0], np.flatnonzero(y == 0), len(y), "benign_group_ids")
    attack[y == 1] = frozen._row_groups(groups[y == 1], np.flatnonzero(y == 1), len(y), "attack_group_ids")
    return folds, mapping, benign, attack


def route_shared(tail, arch, model, X, y, scores, outputs):
    """Apply each tree once and accumulate both G and T on the resulting leaf IDs."""
    g, g_diag = tail.weights_G(y, scores)
    t, t_diag = tail.weights_T(y, scores)
    weighted = [(w, np.where(y == 1, w, 0.), np.where(y == 0, w, 0.), out)
                for w, out in zip((g, t), outputs, strict=True)]
    zeros, total, hgb_active = [0, 0], 0, [0, 0]
    if arch == "RF":
        data = np.asarray(X, dtype=np.float32, order="C")
        trees = model.estimators_
        for estimator in trees:
            tr = estimator.tree_
            ids = estimator.apply(data, check_input=False)
            leaf = tr.children_left == -1
            for j, (_, pos, neg, out) in enumerate(weighted):
                gains, diag = tail.split_gains_with_diag(ids, pos, neg, tr.children_left, tr.children_right, leaf)
                np.add.at(out, tr.feature[~leaf], gains[~leaf] / len(trees))
                zeros[j] += diag["zero_weight_nodes"]
            total += diag["total_internal_nodes"]
        hgb_trees = 0
    else:
        binned = model._bin_mapper.transform(X)
        missing = model._bin_mapper.missing_values_bin_idx_
        hgb_trees = len(model._predictors)
        for (predictor,) in model._predictors:
            nodes = predictor.nodes
            ids = tail.route_hgb(predictor, binned, missing)
            values = nodes["value"][ids]
            leaf = nodes["is_leaf"] != 0
            for j, (w, pos, neg, out) in enumerate(weighted):
                mean = float(np.dot(w, values))
                omega = float(np.sqrt(max(0., float(np.dot(w, (values - mean) ** 2)))))
                gains, diag = tail.split_gains_with_diag(ids, pos, neg, nodes["left"], nodes["right"], leaf)
                if omega > 0:
                    hgb_active[j] += 1
                    np.add.at(out, nodes["feature_idx"][~leaf], omega * gains[~leaf])
                zeros[j] += diag["zero_weight_nodes"]
            total += diag["total_internal_nodes"]
    return {name: diag | dict(zero_weight_nodes=zeros[j], total_internal_nodes=total,
                              zero_weight_node_frac=zeros[j] / total if total else 0.,
                              active_hgb_trees=hgb_active[j], total_hgb_trees=hgb_trees)
            for j, (name, diag) in enumerate((("G", g_diag), ("T", t_diag)))}


def feature_orders(tail, g, clusters, active):
    rf, hgb = g
    c4, c1, c2 = (clusters[key] for key in c.CLUSTERS)
    both = tail.minimax_orders(rf, hgb, c4)
    local = (both[1], both[0], tail.minimax_orders(rf, rf, c4)[1],
             tail.minimax_orders(hgb, hgb, c4)[1], tail.minimax_orders(rf, hgb, c1)[1],
             tail.minimax_orders(rf, hgb, c2)[1])
    return {key: active[indices].tolist() for key, indices in zip(c.ORDERS, local, strict=True)}


def measure(legacy):
    _, peak = legacy.rss(os.getpid())
    c.require(0 < peak <= c.WORKER_CAP, f"Worker peak RSS cap exceeded: {peak}")
    return peak


class Worker:
    def __init__(self, out, mode, fixtures, deadline, active):
        # Resolve libraries before restricting read paths.
        import ctypes
        import multiprocessing.dummy
        import threadpoolctl

        np.savez
        threadpoolctl.threadpool_info()
        self.out, self.deadline, self.active = out, deadline, active
        self.audit = c.PathAudit(mode, out, fixtures).install()
        self.source = c.Source(mode, fixtures)
        self.legacy = c.setup_legacy()
        c.require(self.legacy.AIT_ROLES == c.ROLES, "DEC-107 split contract drift")
        self.tail = c.load_code(c.TAIL, "dec126_frozen_g_full")
        self.selector = c.load_code(c.SELECTOR, "dec126_frozen_selector")
        self.raw = self.source.labels()
        self.names = self.raw["subtype_names"].tolist()

    def occupancy(self):
        return self.active.value

    def run(self, task):
        stage, scope, *keys = task
        start = time.perf_counter()
        with self.active.get_lock():
            self.active.value += 1
        try:
            c.deadline_check(self.deadline)
            info = self.source.info(scope, self.raw)
            with parallel_backend("threading"), threadpool_limits(limits=2 if stage == "D" else 1):
                result = {"C": self.cluster, "U": self.probes, "D": self.downstream}[stage](scope, info, *keys)
            peak = measure(self.legacy)
            c.require(not self.audit.denials, "Worker path audit denials")
            c.deadline_check(self.deadline)
            return dict(task=list(task), result=result, pid=os.getpid(), peak_rss_bytes=peak,
                        wall_s=time.perf_counter() - start, real_data_opens=self.audit.real_data_opens)
        finally:
            self.audit.real_data_opens = 0
            with self.active.get_lock():
                self.active.value -= 1

    def matrix(self, info, mask, roles):
        return self.source.matrices(info, len(self.raw["y"]), mask, roles)

    def cluster(self, scope, info):
        path = c.cluster_path(self.out, scope)
        saved = c.read_checkpoint(path, recover=True, optional=True)
        refs = {str(seed): load_reference(self.source, scope, seed) for seed in c.SEEDS}
        filter_meta, filter_arrays, filter_sha = c.read_checkpoint(c.upstream_path(self.source.history, scope),
                                                                  keys=("rho",))
        rho = filter_arrays["rho"]
        c.require(filter_meta["scope"] == scope and filter_meta["mode"] == self.source.mode
                  and filter_meta["rows"] == len(info["fit"]["y"]) and rho.shape == (c.WIDTH, c.WIDTH)
                  and np.isfinite(rho).all(), "DEC-107 filter checkpoint drift")
        start, cpu = time.perf_counter(), time.process_time()
        if saved is None:
            X = self.matrix(info, list(range(c.WIDTH)), ("fit",))["fit"]
            active = np.flatnonzero(X.max(axis=0) != X.min(axis=0))
            data = np.ascontiguousarray(X[:, active])
            del X
            corr = correlations(self.legacy, data, info["fit"]["y"])
            del data
            sims = cluster_matrices(corr)
            clusters = {key: self.selector.frozen._clusters(sim, len(active)) for key, sim in sims.items()}
        else:
            meta, arrays, _ = saved
            active, clusters = arrays["active_indices"], meta["clusters"]
        parity_sources = {}
        for seed, (meta, sha) in refs.items():
            reference = meta["bundle"]
            c.require(active.tolist() == reference["active_indices"] and clusters["C4"] == reference["clusters"],
                      f"Stage C DEC-107 exact active/C4 parity failed: {scope}/s{seed}")
            parity_sources[seed] = sha
        if saved is not None:
            c.require((saved[0]["scope"], saved[0]["mode"], saved[0]["references"], saved[0]["rho_sha256"]) ==
                      (scope, self.source.mode, parity_sources, filter_sha), "Cluster resume binding drift")
            return saved[2]
        meta = dict(scope=scope, mode=self.source.mode, clusters=clusters, references=parity_sources,
                    rho_sha256=filter_sha, **inversion_counts(corr["R_0"], corr["R_1"]),
                    cluster_wall_s=time.perf_counter() - start, cluster_cpu_s=time.process_time() - cpu,
                    active_workers=self.occupancy(), peak_rss_bytes=measure(self.legacy))
        c.deadline_check(self.deadline)
        return c.checkpoint(path, meta, active_indices=active, **corr, **sims)

    def probes(self, scope, info, seed):
        path = c.upstream_path(self.out, scope, seed)
        saved = c.read_checkpoint(path, recover=True, optional=True)
        cm, ca, cluster_sha = c.read_checkpoint(c.cluster_path(self.out, scope))
        reference, ref_sha = load_reference(self.source, scope, seed)
        if saved is not None:
            meta = saved[0]
            c.require((meta["scope"], meta["seed"], meta["mode"], meta["cluster_sha256"], meta["reference_sha256"]) ==
                      (scope, seed, self.source.mode, cluster_sha, ref_sha), "Probe resume binding drift")
            compare_probe(meta["parity"], reference)
            return saved[2]

        active = ca["active_indices"]
        X = self.matrix(info, active.tolist(), ("fit",))["fit"]
        y = info["fit"]["y"].astype(np.int8, copy=False)
        started, cpu = time.perf_counter(), time.process_time()
        frozen = self.selector.frozen
        folds, mapping, benign, attack = grouped_folds(frozen, y, info["fit"]["group"], seed)
        global_, g, t = (np.zeros((2, len(active))) for _ in range(3))
        oof = np.empty((2, len(y)))
        audits, diagnostics, attempts = [], [], []
        for fold in range(2):
            train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            train, weights, sampling = frozen._training_rows(
                train, y, benign, attack, np.random.default_rng([seed, 0, fold, 0]))
            audits.append(sampling)
            train_x, held_x, train_y, held_y = X[train], X[held], y[train], y[held]
            rf = RandomForestClassifier(n_estimators=50, max_features=0.5, max_depth=16, min_samples_leaf=2,
                                        random_state=seed + fold, n_jobs=2)
            hgb = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=31, learning_rate=0.1,
                                                early_stopping=False, random_state=seed + fold)
            for model, arch in ((rf, "RF50"), (hgb, "HGB60")):
                record = dict(kind="upstream", scope=scope, seed=seed, arch=arch, fold=fold,
                              shape=list(train_x.shape), mask_sha256=c.mask_sha(active.tolist()),
                              config=model.get_params(deep=False), sample_weight=weights is not None,
                              active_workers=self.occupancy())
                done = c.recorded_fit(self.out, self.deadline, record,
                                      lambda: model.fit(train_x, train_y, sample_weight=weights))
                attempts.append(done["attempt"])
            rf.n_jobs = 1
            global_[0] += rf.feature_importances_
            global_[1] += frozen._hgb_split_gains(hgb, len(active))
            for j, (model, arch) in enumerate(((rf, "RF"), (hgb, "HGB"))):
                scores = model.predict_proba(held_x)[:, 1]
                oof[j, held] = scores
                diagnostics.append(dict(fold=fold, arch=arch, **route_shared(
                    self.tail, arch, model, held_x, held_y, scores, (g[j], t[j]))))
            del train_x, held_x, train_y, held_y, rf, hgb, model
            c.deadline_check(self.deadline)

        global_scores, g_scores, t_scores = (self.tail.simplex_normalize(v) for v in (global_, g, t))
        parity = dict(active_indices=active.tolist(), clusters=cm["clusters"]["C4"], bed_folds=mapping,
                      global_rf=global_scores[0].tolist(), global_hgb=global_scores[1].tolist(),
                      tail_rf=t_scores[0].tolist(), tail_hgb=t_scores[1].tolist(), fold_sampling_audit=audits,
                      oof_pauc_1pct={arch: frozen._tail_pauc(scores[y == 1], scores[y == 0])
                                    for arch, scores in zip(("RF", "HGB"), oof, strict=True)})
        diffs = compare_probe(parity, reference)
        standalone = time.perf_counter() - started
        orders = feature_orders(self.tail, g_scores, cm["clusters"], active)
        masks = {method: {str(k): c.mask_record(order, k) for k in c.KS} for method, order in orders.items()}
        arrays = {method: np.asarray(order) for method, order in orders.items()}
        arrays.update({c.mask_array(method, k): np.asarray(masks[method][str(k)]["mask"])
                       for method in c.ORDERS for k in c.KS})
        meta = dict(scope=scope, seed=seed, mode=self.source.mode, cluster_sha256=cluster_sha,
                    reference_sha256=ref_sha, parity=parity, max_abs_diffs=diffs, diagnostics=diagnostics,
                    selection_wall_s=standalone + cm["cluster_wall_s"], probe_and_route_wall_s=standalone,
                    scope_cluster_wall_s=cm["cluster_wall_s"], selection_cpu_s=time.process_time() - cpu,
                    scope_cluster_cpu_s=cm["cluster_cpu_s"], masks=masks, attempts=attempts,
                    active_workers=self.occupancy(), peak_rss_bytes=measure(self.legacy))
        return c.checkpoint(path, meta, active_indices=active, g_rf=g_scores[0], g_hgb=g_scores[1],
                            g_rf_raw=g[0], g_hgb_raw=g[1], t_rf_raw=t[0], t_hgb_raw=t[1], **arrays)

    def downstream(self, scope, info, seed, k, method):
        c.require_g_full(method)
        unit = self.out / "downstream" / f"{scope}__s{seed}__k{k}.json"
        prior = c.read_json(unit) if unit.exists() else None
        probe, _, probe_sha = c.read_checkpoint(c.upstream_path(self.out, scope, seed), keys=())
        mask = probe["masks"][method][str(k)]["mask"]
        sha = c.mask_sha(mask)
        before, manifest_sha = self.source.manifest(scope, info, self.names)
        identities, matrix = {}, None
        for clf in c.CLFS:
            c.deadline_check(self.deadline)
            cfg = self.legacy.config(clf, seed, 2)
            path = c.model_path(self.out, scope, seed, clf, sha)
            historic = c.model_path(self.source.history, scope, seed, clf, sha)
            args = (scope, seed, clf, mask, info, cfg, self.source.mode)
            own = c.read_model(path, *args, own=True, recover=True, optional=True)
            if own is not None:
                original = prior["models"][clf]["origin"] if prior else "alias_dec126"
                c.require(original in ("new", "alias_dec126"), "Local checkpoint origin drift")
                origin, item, source = original, own, path.name
            else:
                reference = c.eligible_history(before, seed, clf, mask)
                if reference is not None:
                    item = c.read_model(historic, *args)
                    c.require(item[2] == reference["file_sha256"], "DEC-107 alias manifest SHA-256 drift")
                    origin, source = "reused_dec107", historic.name
                else:
                    c.require(prior is None, f"Completed downstream checkpoint disappeared: {path}")
                    if matrix is None:
                        matrix = self.matrix(info, mask, ("fit", *c.targets(scope)))
                    model, preds = self.fit_downstream(scope, seed, clf, cfg, mask, info, matrix)
                    c.deadline_check(self.deadline)
                    file_sha = c.checkpoint(path, model, mask=np.asarray(mask, dtype=np.int64), **preds)
                    origin, source, item = "new", path.name, (model, preds, file_sha)
            identities[clf] = dict(origin=origin, source=source, file_sha256=item[2], mask_sha256=sha,
                                   mask=mask, canonical_method=method)
        record = dict(scope=scope, seed=seed, k=k, method=method, models=identities, probe_sha256=probe_sha,
                      history_manifest_sha256=manifest_sha, label_hashes=c.label_hashes(scope, info))
        if prior is not None:
            c.require(record == prior, f"Completed downstream unit drift: {unit}")
        else:
            c.write_json(unit, record)
        return c.digest(unit)

    def fit_downstream(self, scope, seed, clf, cfg, mask, info, matrix):
        factories = dict(RF100=RandomForestClassifier, HGB=HistGradientBoostingClassifier,
                         LR=LogisticRegression, MLP=MLPClassifier)
        params = cfg["params"].copy()
        if clf == "MLP":
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        model = factories[clf](**params)
        X, y = matrix["fit"], info["fit"]["y"]
        record = dict(scope=scope, seed=seed, arch=clf, method=c.G, mask_sha256=c.mask_sha(mask),
                      shape=list(X.shape), active_workers=self.occupancy())
        scaler, preprocess = None, None
        if cfg["scaler"]:
            scaler = StandardScaler()
            aux = c.recorded_fit(self.out, self.deadline, record | dict(
                kind="preprocess", config=scaler.get_params(deep=False)), lambda: scaler.fit(X, y))
            preprocess = aux["attempt"]
            X = scaler.transform(X)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            finished = c.recorded_fit(self.out, self.deadline, record | dict(kind="downstream", config=cfg),
                                      lambda: model.fit(X, y))
        del X
        start, cpu = time.perf_counter(), time.process_time()
        preds = {}
        for part in c.targets(scope):
            data = matrix[part] if scaler is None else scaler.transform(matrix[part])
            preds[part] = np.array(model.predict_proba(data)[:, 1], dtype=np.float64, copy=True)
            del data
            c.deadline_check(self.deadline)
        predict_wall, predict_cpu = time.perf_counter() - start, time.process_time() - cpu
        c.validate_predictions(preds, scope, info, own=True)
        messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        return dict(scope=scope, seed=seed, clf=clf, mode=self.source.mode, method=c.G, origin="new",
                    mask_sha256=record["mask_sha256"], fit_rows=len(y), config=cfg, attempt=finished["attempt"],
                    preprocess_attempt=preprocess, label_hashes=c.label_hashes(scope, info),
                    fit_wall_s=finished["wall_s"], fit_cpu_s=finished["cpu_s"],
                    predict_wall_s=predict_wall, predict_cpu_s=predict_cpu,
                    active_workers=record["active_workers"], peak_rss_bytes=measure(self.legacy),
                    converged=not messages, convergence_warnings=messages,
                    n_iter=int(np.max(model.n_iter_)) if hasattr(model, "n_iter_") else None), preds

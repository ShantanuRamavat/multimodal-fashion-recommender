"""LightGBM ranking: the frozen baseline, and the ranker that adds deep signals.

All variants get the same label week, sampling, hyperparameters and early stopping.

Usage:
    python -m mfr.ranking.gbm --variant baseline      # heuristic candidates, classic features
    python -m mfr.ranking.gbm --variant tower_gbm     # two-tower candidates, classic features
    python -m mfr.ranking.gbm --variant full          # plus similarity, tower and sequence signals
"""
import argparse
import time

import lightgbm as lgb
import numpy as np

from mfr.baselines.candidates import heuristic
from mfr.baselines.simple import popular, repurchase
from mfr.config import DATA, MODELS, WINDOWS, save_result
from mfr.data import load
from mfr.eval import frozen
from mfr.ranking import features as FE

CAND = DATA / "candidates"
PARAMS = {
    "objective": "lambdarank", "lambdarank_truncation_level": 20, "learning_rate": 0.05, "num_leaves": 63,
    "min_data_in_leaf": 200, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5,
    "metric": "map", "eval_at": [12], "verbosity": -1, "num_threads": 8, "seed": 0, "max_bin": 127,
}
VARIANTS = {
    "baseline": FE.BASE_COLS,
    "tower_gbm": FE.BASE_COLS,
    "tower_sim": FE.BASE_COLS + FE.SIM_COLS + FE.TOWER_COLS,
    "full": FE.FULL_COLS,
}


def held_out(cust: np.ndarray) -> np.ndarray:
    """30% of customers never train the ranker, so the reranker can learn from honest ranker scores."""
    return (cust.astype(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)) % np.uint64(10) < 3


class Window:
    """Candidates, labels and features for one label window."""

    def __init__(self, window: str, variant: str, source: str = "hybrid"):
        self.start, self.end = WINDOWS[window]
        self.cols = VARIANTS[variant]
        self.truth = load.truth(self.start, self.end)
        self.cust = self.truth.customers
        self.fs = FE.FeatureStore(self.start, similarity="s_image_mean" in self.cols)
        self.tower = self.seq = None
        if variant == "baseline":
            self.items = heuristic(self.fs.hist, self.cust, self.start, self.fs.n_items, self.fs.code,
                                   self.fs.cust[:, 0])
        else:
            z = np.load(CAND / f"{source}_{window}.npz")
            assert (z["customers"] == self.cust).all()
            self.items = z["items"]
            if "s_tower" in self.cols:
                self.tower = z["scores"]
            if "s_seq" in self.cols:
                self.seq = np.load(CAND / f"{source}_{window}_seq.npy")

    def features(self, rows: np.ndarray) -> np.ndarray:
        pick = lambda x: None if x is None else x[rows]  # noqa: E731
        return self.fs.build(self.cust[rows], self.items[rows], pick(self.tower), pick(self.seq))

    def training_set(self, rows: np.ndarray, n_neg: int | None, seed: int = 0, chunk: int = 1500):
        """Rows with at least one bought candidate; every positive plus n_neg random negatives."""
        rng = np.random.default_rng(seed)
        hit = frozen.hits(self.items, self.truth)
        rows = rows[hit[rows].any(1)]
        X, y, group = [], [], []
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            f = self.features(r)
            h = hit[r]
            keep = np.ones_like(h) if n_neg is None else h | (rng.random(h.shape) < n_neg / h.shape[1])
            X.append(f[keep.ravel()])
            y.append(h[keep])
            group.append(keep.sum(1))
        return np.concatenate(X), np.concatenate(y).astype(np.int8), np.concatenate(group)

    def rank(self, model: lgb.Booster, k: int, rows: np.ndarray | None = None, chunk: int = 1500):
        rows = np.arange(len(self.cust)) if rows is None else rows
        ids, scores = [], []
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            p = model.predict(self.features(r), num_threads=8).reshape(len(r), -1)
            p = np.where(self.items[r] < 0, -np.inf, p)
            o = np.argsort(-p, axis=1, kind="stable")[:, :k]
            ids.append(np.take_along_axis(self.items[r], o, 1))
            scores.append(np.take_along_axis(p, o, 1).astype(np.float32))
        return np.concatenate(ids), np.concatenate(scores)


def train(variant: str, source: str = "hybrid", rounds: int = 500, tag: str | None = None) -> lgb.Booster:
    cols = VARIANTS[variant]
    t0 = time.time()
    w = Window("rank_train", variant, source)
    rows = np.flatnonzero(~held_out(w.cust))
    X, y, g = w.training_set(rows, 80)
    print(f"{variant}: train {X.shape} positives {y.sum():,} in {time.time() - t0:.0f}s", flush=True)
    dtrain = lgb.Dataset(X, y, group=g, feature_name=list(cols), params=PARAMS, free_raw_data=True)
    dtrain.construct()
    del X, w
    v = Window("val", variant, source)
    vr = np.random.default_rng(1).choice(len(v.cust), min(6000, len(v.cust)), replace=False)
    Xv, yv, gv = v.training_set(vr, None)
    dval = lgb.Dataset(Xv, yv, group=gv, reference=dtrain)
    del v
    model = lgb.train(PARAMS, dtrain, rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(100)])
    MODELS.mkdir(parents=True, exist_ok=True)
    model.save_model(MODELS / f"gbm_{tag or variant}.txt")
    print(f"{variant}: {model.best_iteration} trees, {time.time() - t0:.0f}s", flush=True)
    # A trained booster keeps its whole training set in memory. The saved file holds only the best trees.
    return lgb.Booster(model_file=str(MODELS / f"gbm_{tag or variant}.txt"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--source", default="hybrid", help="candidate files: hybrid, or full for two-tower only")
    p.add_argument("--tag")
    p.add_argument("--windows", nargs="*", default=["val"])
    p.add_argument("--export", action="store_true", help="save the top 50 for the reranker")
    a = p.parse_args()
    tag = a.tag or a.variant
    model = train(a.variant, a.source, tag=tag)
    imp = dict(sorted(zip(model.feature_name(), model.feature_importance("gain"), strict=True), key=lambda x: -x[1]))
    total = sum(imp.values())
    for win in a.windows:
        w = None  # free the previous window before loading the next
        w = Window(win, a.variant, a.source)
        ids, scores = w.rank(model, 50)
        rep = frozen.ranking_report(ids, w.truth)
        prior = load.item_counts(w.start, w.fs.n_items)
        rep["catalog"] = frozen.catalog_health(ids, prior, w.fs.n_items)
        rep["recall50"] = frozen.bootstrap_ci(frozen.recall_at_k(frozen.hits(ids, w.truth), np.diff(w.truth.offsets), 50))
        out = {"trees": model.num_trees(), "metrics": rep,
               "importance": {k: round(v / total, 4) for k, v in list(imp.items())[:20]}}
        if a.variant == "baseline":
            backup = popular(w.start, 600).astype(np.int64)
            for name, pred in (("popular", np.broadcast_to(backup[:500], (len(w.cust), 500))),
                               ("repurchase", repurchase(w.fs.hist, w.cust, 500, backup)),
                               ("heuristic_candidates", w.items)):
                out[name] = {**frozen.ranking_report(pred, w.truth),
                             **frozen.retrieval_report(pred, w.truth, prior, ks=(100, min(500, pred.shape[1]))),
                             "catalog": frozen.catalog_health(pred, prior, w.fs.n_items)}
                print(win, name, round(out[name]["map12"]["mean"], 5), flush=True)
        save_result(f"ranking_{tag}_{win}", out)
        print(win, tag, {k: round(v["mean"], 5) for k, v in rep.items() if "mean" in v}, flush=True)
        np.savez(CAND / f"ranked_{tag}_{win}.npz", customers=w.cust, items=ids[:, :50], scores=scores[:, :50])
    if a.export:  # held-out customers of the training week, for the reranker
        w = None
        w = Window("rank_train", a.variant, a.source)
        rows = np.flatnonzero(held_out(w.cust))
        ids, scores = w.rank(model, 50, rows)
        np.savez(CAND / f"ranked_{tag}_rank_train.npz", customers=w.cust[rows], items=ids, scores=scores)


if __name__ == "__main__":
    main()

"""Inputs shared by the language model reranker and its distilled student."""
from dataclasses import dataclass

import numpy as np

from mfr.config import DATA, WINDOWS
from mfr.data import load
from mfr.ranking.gbm import CAND


@dataclass
class RerankSet:
    window: str
    asof: int
    customers: np.ndarray
    items: np.ndarray  # [N, 50] in ranker order
    scores: np.ndarray  # ranker scores
    labels: np.ndarray  # bought in the window
    hist_items: np.ndarray
    hist_days: np.ndarray
    age: np.ndarray
    truth: load.Truth


def subset(truth: load.Truth, cust: np.ndarray) -> load.Truth:
    pos = np.searchsorted(truth.customers, cust)
    n = np.diff(truth.offsets)[pos]
    idx = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(truth.offsets[pos], n)
    return load.Truth(cust, np.concatenate([[0], np.cumsum(n)]).astype(np.int64), truth.items[idx])


def get(window: str, tag: str = "full", n: int | None = None, need_positive: bool = False, seed: int = 7,
        hist_len: int = 20) -> RerankSet:
    """A fixed random sample of customers. The same seed always picks the same customers."""
    from mfr.eval.frozen import hits

    start, end = WINDOWS[window]
    z = np.load(CAND / f"ranked_{tag}_{window}.npz")
    cust, items, scores = z["customers"], z["items"], z["scores"]
    truth = subset(load.truth(start, end), cust)
    label = hits(items, truth)
    rows = np.arange(len(cust))
    if need_positive:
        rows = rows[label.any(1)]
    if n is not None and n < len(rows):
        rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    hist = load.history(start)
    hi, hd = hist.last(cust[rows], hist_len)
    age = load.customers()["age"].cast(float).to_numpy()[cust[rows]]
    return RerankSet(window, start, cust[rows], items[rows], scores[rows], label[rows], hi, hd, age,
                     subset(truth, cust[rows]))


def cached(window: str, n: int, seed: int = 7, need_positive: bool = False) -> RerankSet:
    """`get`, saved to disk. Reading the full purchase history takes gigabytes that a scoring run needs for the model."""
    f = DATA / "reranker" / f"set_{window}_{n}_{seed}{'_pos' if need_positive else ''}.npz"
    if not f.exists() or f.stat().st_mtime < (CAND / f"ranked_full_{window}.npz").stat().st_mtime:
        s = get(window, n=n, seed=seed, need_positive=need_positive)
        f.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in vars(s).items() if isinstance(v, np.ndarray)}
        np.savez(f, **arrays, **{f"truth_{k}": v for k, v in vars(s.truth).items()})
    z = np.load(f)
    truth = load.Truth(*(z[f"truth_{k}"] for k in ("customers", "offsets", "items")))
    return RerankSet(window, WINDOWS[window][0], truth=truth,
                     **{k: z[k] for k in z.files if not k.startswith("truth_")})


def blend(ranker: np.ndarray, llm: np.ndarray, w: float) -> np.ndarray:
    """Standardise both scores within each request, then mix them."""
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)  # noqa: E731
    return (1 - w) * z(ranker) + w * z(llm)


def reorder(items: np.ndarray, score: np.ndarray) -> np.ndarray:
    return np.take_along_axis(items, np.argsort(-score, axis=1, kind="stable"), 1)

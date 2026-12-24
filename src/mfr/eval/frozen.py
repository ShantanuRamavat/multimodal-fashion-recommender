"""Frozen evaluation code.

Every number in the README comes from this file. It was written before any deep model was trained, and
tests/test_eval.py pins its SHA-256, so it cannot change without a test failing.

`truth` is any object with `customers`, `offsets` and `items` arrays (CSR of distinct bought items).
`preds` is an int array [len(truth.customers), K], best first, -1 for empty slots, no repeats in a row.
"""
import hashlib
from pathlib import Path

import numpy as np


def code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def hits(preds: np.ndarray, truth) -> np.ndarray:
    """Boolean [N, K]: was each recommended item bought in the window?"""
    n, k = preds.shape
    assert n == len(truth.customers)
    base = int(max(preds.max(initial=0), truth.items.max(initial=0))) + 2
    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(truth.offsets))
    keys = np.sort(row * base + truth.items)
    query = np.arange(n, dtype=np.int64)[:, None] * base + np.where(preds < 0, base - 1, preds)
    pos = np.minimum(np.searchsorted(keys, query.ravel()), len(keys) - 1)
    return (keys[pos] == query.ravel()).reshape(n, k)


def ap_at_k(hit: np.ndarray, n_true: np.ndarray, k: int = 12) -> np.ndarray:
    h = hit[:, :k].astype(np.float64)
    prec = np.cumsum(h, axis=1) / np.arange(1, h.shape[1] + 1)
    return (prec * h).sum(1) / np.minimum(n_true, k)


def ndcg_at_k(hit: np.ndarray, n_true: np.ndarray, k: int = 12) -> np.ndarray:
    h = hit[:, :k].astype(np.float64)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.concatenate([[0.0], np.cumsum(disc)])[np.minimum(n_true, k)]
    return (h * disc[: h.shape[1]]).sum(1) / ideal


def recall_at_k(hit: np.ndarray, n_true: np.ndarray, k: int) -> np.ndarray:
    return hit[:, :k].sum(1) / n_true


def subset_truth(truth, item_mask: np.ndarray):
    """Keep only bought items where item_mask is True. Returns (row indices kept, truth for those rows)."""
    keep = item_mask[truth.items]
    row = np.repeat(np.arange(len(truth.customers)), np.diff(truth.offsets))[keep]
    rows, counts = np.unique(row, return_counts=True)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return rows, type(truth)(truth.customers[rows], offsets, truth.items[keep])


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean with a 95% percentile interval from resampling customers."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Interval for mean(a - b), and for the relative lift of a over b, on the same customers."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out = bootstrap_ci(a - b, n_boot, seed)
    rng = np.random.default_rng(seed)
    lifts = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        lifts.append(a[i].mean() / max(b[i].mean(), 1e-12) - 1)
    lo, hi = np.percentile(lifts, [2.5, 97.5])
    out["lift"] = {"mean": float(a.mean() / max(b.mean(), 1e-12) - 1), "lo": float(lo), "hi": float(hi)}
    return out


def ranking_values(preds: np.ndarray, truth) -> dict[str, np.ndarray]:
    """Per-customer MAP@12 and NDCG@12 terms."""
    hit, n_true = hits(preds[:, :12], truth), np.diff(truth.offsets)
    return {"map12": ap_at_k(hit, n_true), "ndcg12": ndcg_at_k(hit, n_true)}


def ranking_report(preds: np.ndarray, truth) -> dict:
    return {k: bootstrap_ci(v) for k, v in ranking_values(preds, truth).items()}


def retrieval_report(preds: np.ndarray, truth, prior_counts: np.ndarray, new_max: int = 5,
                     ks: tuple[int, ...] = (100, 500)) -> dict:
    """Recall at each K, overall and for items with fewer than `new_max` purchases before the window."""
    out = {}
    hit, n_true = hits(preds, truth), np.diff(truth.offsets)
    for k in ks:
        out[f"recall{k}"] = bootstrap_ci(recall_at_k(hit, n_true, k))
    rows, new_truth = subset_truth(truth, prior_counts < new_max)
    if len(rows):
        hit, n_true = hits(preds[rows], new_truth), np.diff(new_truth.offsets)
        for k in ks:
            out[f"new_item_recall{k}"] = bootstrap_ci(recall_at_k(hit, n_true, k))
    return out


def catalog_health(preds: np.ndarray, prior_counts: np.ndarray, n_items: int, k: int = 12) -> dict:
    """Share of the catalog shown, and how popular the shown items are (mean popularity percentile)."""
    p = preds[:, :k]
    shown = np.bincount(p[p >= 0], minlength=n_items)
    order = np.argsort(np.argsort(prior_counts, kind="stable"), kind="stable") / max(n_items - 1, 1)
    s = np.sort(shown)
    gini = float((2 * np.arange(1, n_items + 1) - n_items - 1).dot(s) / (n_items * max(s.sum(), 1)))
    return {
        "coverage": float((shown > 0).mean()),
        "popularity_percentile": float((order * shown).sum() / max(shown.sum(), 1)),
        "gini": gini,
    }

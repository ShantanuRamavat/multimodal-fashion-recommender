"""Candidates for the LightGBM baseline. No learned model is involved."""
import numpy as np

from mfr.baselines.simple import fill, popular, popular_by_age
from mfr.data import load


def siblings(end: int, n_items: int, code: np.ndarray, m: int = 4) -> np.ndarray:
    """For each product, the best-selling recent variants of the same design. -1 = none."""
    recent = load.item_counts(end, n_items, end - 28)
    order = np.lexsort((-recent, code))
    order = order[recent[order] > 0]
    c = code[order]
    start = np.concatenate([[0], np.flatnonzero(np.diff(c)) + 1])
    size = np.diff(np.concatenate([start, [len(c)]]))
    table = np.full((code.max() + 1, m), -1, np.int64)
    for j in range(m):
        ok = size > j
        table[c[start[ok]], j] = order[start[ok] + j]
    return table[code]


def heuristic(hist: load.History, cust: np.ndarray, end: int, n_items: int, code: np.ndarray, ages: np.ndarray,
              k: int = 200) -> np.ndarray:
    """Recent purchases, their colour variants, then best sellers for the age group and overall."""
    items, _ = hist.last(cust, 30)
    recent = items[:, ::-1].astype(np.int64) - 1
    sib = siblings(end, n_items, code)
    s = np.where(recent[:, :12, None] >= 0, sib[np.maximum(recent[:, :12], 0)], -1).reshape(len(cust), -1)
    group, by_age = popular_by_age(end, k, ages)
    own = fill(np.concatenate([recent, s], 1), by_age[group[cust]].astype(np.int64), k)
    return fill(own.astype(np.int64), popular(end, k).astype(np.int64), k)

"""Popularity and repeat-purchase baselines."""
import numpy as np

from mfr.data import load


def popular(end: int, k: int, days: int = 7) -> np.ndarray:
    """Best sellers in the last `days` days before `end`."""
    a = load.transactions(end - days, end, ["a"])["a"].to_numpy()
    counts = np.bincount(a)
    return np.argsort(-counts, kind="stable")[:k].astype(np.int32)


def popular_by_age(end: int, k: int, ages: np.ndarray, days: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Best sellers per age group. Returns (group of each customer, [n_groups, k] items)."""
    edges = np.array([20, 25, 30, 35, 45, 55, 65])
    group = np.digitize(np.nan_to_num(ages, nan=32.0), edges)
    t = load.transactions(end - days, end, ["c", "a"])
    c, a = t["c"].to_numpy(), t["a"].to_numpy()
    out = np.stack([np.argsort(-np.bincount(a[group[c] == g], minlength=k), kind="stable")[:k]
                    for g in range(len(edges) + 1)])
    return group, out.astype(np.int32)


def fill(primary: np.ndarray, backup: np.ndarray, k: int) -> np.ndarray:
    """Row-wise: take `primary` (-1 = empty), then `backup`, dropping repeats, until k items."""
    if backup.ndim == 1:
        backup = np.broadcast_to(backup, (len(primary), len(backup)))
    x = np.concatenate([primary, backup], axis=1)
    order = np.argsort(x, axis=1, kind="stable")
    s = np.take_along_axis(x, order, 1)
    dup_sorted = np.concatenate([np.zeros((len(x), 1), bool), s[:, 1:] == s[:, :-1]], axis=1)
    bad = np.zeros_like(dup_sorted)
    np.put_along_axis(bad, order, dup_sorted, 1)
    bad |= x < 0
    keep = np.argsort(bad, axis=1, kind="stable")[:, :k]
    out = np.take_along_axis(x, keep, 1)
    return np.where(np.take_along_axis(bad, keep, 1), -1, out).astype(np.int32)


def repurchase(hist: load.History, cust: np.ndarray, k: int, backup: np.ndarray) -> np.ndarray:
    """Most recently bought items first, then popular items."""
    items, _ = hist.last(cust, k * 3)
    return fill(items[:, ::-1].astype(np.int64) - 1, backup, k)

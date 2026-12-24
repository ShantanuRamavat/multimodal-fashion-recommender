"""Guarantee that a shopper's own recent products and their colour variants are among the 500 candidates.

On the validation week the two-tower model finds only 75% of repeat and same-design purchases, and those are the most
certain candidates there are. They replace the lowest-scored tower items, so the ranker still receives exactly 500.

Usage: python -m mfr.retrieval.merge --source full      # writes data/candidates/hybrid_<window>.npz
"""
import argparse

import numpy as np

from mfr.baselines.candidates import siblings
from mfr.config import DATA, WINDOWS
from mfr.data import load

CAND = DATA / "candidates"
RECENT, VARIANTS_OF = 30, 12


def own_products(hist: load.History, cust: np.ndarray, sib: np.ndarray) -> np.ndarray:
    """Item indices, -1 where empty: the last 30 purchases, then variants of the last 12."""
    items, _ = hist.last(cust, RECENT)
    recent = items[:, ::-1].astype(np.int64) - 1
    s = np.where(recent[:, :VARIANTS_OF, None] >= 0, sib[np.maximum(recent[:, :VARIANTS_OF], 0)], -1)
    return np.concatenate([recent, s.reshape(len(cust), -1)], 1)


def add_own(ids: np.ndarray, scores: np.ndarray, own: np.ndarray, user: np.ndarray, unit: np.ndarray):
    """One request. `ids` must be sorted by score, best first."""
    own = np.unique(own[own >= 0])
    others = ~np.isin(ids, own)  # own products already in the tail must survive the cut too
    keep = len(ids) - len(own)
    return (np.concatenate([ids[others][:keep], own.astype(ids.dtype)]),
            np.concatenate([scores[others][:keep],
                            (unit[own].astype(np.float32) @ user.astype(np.float32)).astype(scores.dtype)]))


def main(source: str = "full", out: str = "hybrid") -> None:
    arts = load.articles()
    _, code = np.unique(arts["product_code"].to_numpy(), return_inverse=True)
    for window, (start, _) in WINDOWS.items():
        z = np.load(CAND / f"{source}_{window}.npz")
        cust, ids, scores, user, unit = (z[k] for k in ("customers", "items", "scores", "user", "item_vectors"))
        own = own_products(load.history(start), cust, siblings(start, arts.height, code))
        for r in range(len(cust)):
            ids[r], scores[r] = add_own(ids[r], scores[r], own[r], user[r], unit)
        np.savez(CAND / f"{out}_{window}.npz", customers=cust, items=ids, scores=scores)
        print(window, f"{len(cust)} customers", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="full")
    p.add_argument("--out", default="hybrid")
    a = p.parse_args()
    main(a.source, a.out)

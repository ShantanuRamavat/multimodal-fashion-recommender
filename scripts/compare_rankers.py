"""Paired comparisons between rankers on the same customers, with bootstrap intervals.

Usage: python scripts/compare_rankers.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mfr.config import DATA, WINDOWS, save_result  # noqa: E402
from mfr.data import load  # noqa: E402
from mfr.eval import frozen  # noqa: E402

PAIRS = [("full", "baseline"), ("tower_gbm", "baseline"), ("tower_sim", "tower_gbm"), ("full", "tower_sim")]


def main() -> None:
    out = {}
    for w in ("val", "test"):
        truth = load.truth(*WINDOWS[w])
        n, ap, nd = np.diff(truth.offsets), {}, {}
        for tag in {t for p in PAIRS for t in p}:
            z = np.load(DATA / "candidates" / f"ranked_{tag}_{w}.npz")
            assert (z["customers"] == truth.customers).all()
            h = frozen.hits(z["items"], truth)
            ap[tag], nd[tag] = frozen.ap_at_k(h, n, 12), frozen.ndcg_at_k(h, n, 12)
        out[w] = {f"{a} - {b}": {"map12": frozen.paired_diff_ci(ap[a], ap[b]), "map12_relative": float(ap[a].mean() / ap[b].mean() - 1),
                                 "ndcg12": frozen.paired_diff_ci(nd[a], nd[b])} for a, b in PAIRS}
        for k, v in out[w].items():
            m = v["map12"]
            print(w, k, f"MAP@12 {m['mean']:+.5f} [{m['lo']:+.5f}, {m['hi']:+.5f}] {v['map12_relative']:+.1%}")
    save_result("ranking_paired", out)


if __name__ == "__main__":
    main()

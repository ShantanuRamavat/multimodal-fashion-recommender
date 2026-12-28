"""Nightly batch recommendations for every customer in the bundle.

Usage: python -m mfr.serving.batch
"""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mfr.config import DATA
from mfr.serving.engine import Engine
from mfr.serving.export import BUNDLE


def main(limit: int | None = None, workers: int = 6) -> None:
    root = BUNDLE / (BUNDLE / "CURRENT").read_text().strip()
    eng = Engine(root, rerank_budget_ms=5000, threads=1)
    n = min(limit or len(eng.store.customer_id), len(eng.store.customer_id))
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(eng.recommend, range(n)))
    out = DATA / "batch"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "tmp.npz", items=np.array([r.items for r in res], np.int32), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
             bundle=eng.meta["version"])
    (out / "tmp.npz").replace(out / "recommendations.npz")  # readers never see a half-written file
    print(f"{n} customers in {time.time() - t0:.0f}s; sources: "
          f"{dict(Counter(r.source for r in res))}")


if __name__ == "__main__":
    main()

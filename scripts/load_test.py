"""Closed-loop load test of the real-time API, with the time spent in each stage.

The target is fixed in advance: p95 at or below 100 ms at 20 requests per second.

Usage: python scripts/load_test.py --url http://localhost:8000
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
TARGET = {"p95_ms": 100, "requests_per_s": 20}


async def level(url: str, concurrency: int, seconds: float, customers: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lat, stages, sources, errors = [], {}, {}, 0
    stop = time.perf_counter() + seconds

    async def worker(client):
        nonlocal errors
        while time.perf_counter() < stop:
            t0 = time.perf_counter()
            try:
                r = await client.get(f"{url}/recommend/{rng.integers(customers)}")
                r.raise_for_status()
            except httpx.HTTPError:
                errors += 1
                continue
            lat.append((time.perf_counter() - t0) * 1e3)
            j = r.json()
            sources[j["source"]] = sources.get(j["source"], 0) + 1
            for k, v in j["stages_ms"].items():
                stages.setdefault(k, []).append(v)

    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(timeout=10, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        took = time.perf_counter() - t0
    return {"concurrency": concurrency, "requests": len(lat), "errors": errors, "requests_per_s": len(lat) / took,
            "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)), "sources": sources,
            "stages": {k: {"p50_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in stages.items()}}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--name", default="load_test")
    a = p.parse_args()
    ready = httpx.get(f"{a.url}/readyz", timeout=10).json()
    await level(a.url, 4, 4, ready["customers"], 99)  # warm-up, not reported
    runs = []
    for i, c in enumerate(a.levels):
        runs.append(await level(a.url, c, a.seconds, ready["customers"], i))
        r = runs[-1]
        print(f"c={c}: {r['requests_per_s']:.1f} req/s p50 {r['p50_ms']:.0f} p95 {r['p95_ms']:.0f} ms {r['sources']}", flush=True)
    ok = [r for r in runs if r["p95_ms"] <= TARGET["p95_ms"] and not r["errors"]]
    best = max(ok, key=lambda r: r["requests_per_s"]) if ok else None
    from mfr.config import save_result

    save_result(a.name, {"target": TARGET, "met": bool(best and best["requests_per_s"] >= TARGET["requests_per_s"]),
                         "best_within_target": best, "runs": runs})


if __name__ == "__main__":
    asyncio.run(main())

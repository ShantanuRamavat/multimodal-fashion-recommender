"""Check and time three exact top-K searches on the same GPU: PyTorch, FAISS and this project's kernel.

FAISS with GPU support on Windows comes from conda-forge, so each engine runs in its own process and exchanges .npy files.

Usage:
    python native/topk/benchmark.py check                       # correctness before speed
    python native/topk/benchmark.py run --engine torch|cuda|faiss
    python native/topk/benchmark.py profile                     # time per stage of the kernel
    python native/topk/benchmark.py report
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
WORK = ROOT / "data" / "topk"
BATCHES = [1, 8, 64, 256, 1024, 4096]
K = 500


def data() -> tuple[np.ndarray, np.ndarray]:
    """The trained two-tower vectors, copied out so that every engine reads the same bytes."""
    if not (WORK / "items.npy").exists():
        WORK.mkdir(parents=True, exist_ok=True)
        z = np.load(ROOT / "data" / "candidates" / "full_test.npz")
        np.save(WORK / "items.npy", z["item_vectors"].astype(np.float32))
        np.save(WORK / "users.npy", z["user"][:8192].astype(np.float32))
    return np.load(WORK / "items.npy"), np.load(WORK / "users.npy")


class Torch:
    def __init__(self, items, max_batch):
        import torch

        self.t = torch
        self.items = torch.from_numpy(items).cuda()

    def put(self, u):
        return self.t.from_numpy(u).cuda()

    def search(self, u):
        with self.t.inference_mode():
            s, i = self.t.topk(u @ self.items.T, K, dim=1)
        self.t.cuda.synchronize()
        return i, s

    def host(self, r):
        return r[0].cpu().numpy(), r[1].cpu().numpy()


class Cuda(Torch):
    """This project's kernel, fed with device pointers from PyTorch tensors."""

    def __init__(self, items, max_batch):
        import torch

        sys.path.insert(0, str(HERE / "build"))
        import mfr_topk

        self.t = torch
        self.index = mfr_topk.TopKIndex(items, max_batch=min(max_batch, 1024))
        self.stats = {"passes": 0, "retried_users": 0}

    def search(self, u):
        i = self.t.empty((len(u), K), dtype=self.t.int32, device="cuda")
        s = self.t.empty((len(u), K), dtype=self.t.float32, device="cuda")
        self.t.cuda.synchronize()
        st = self.index.search_device(u.data_ptr(), len(u), K, i.data_ptr(), s.data_ptr())
        self.stats["passes"] += st.passes
        self.stats["retried_users"] += st.retried_users
        return i, s


class Faiss:
    def __init__(self, items, max_batch):
        import faiss

        self.res = faiss.StandardGpuResources()
        self.res.setTempMemory(64 << 20)
        self.index = faiss.GpuIndexFlatIP(self.res, items.shape[1])
        self.index.add(items)

    def put(self, u):
        return u

    def search(self, u):
        s, i = self.index.search(u, K)
        return i, s

    def host(self, r):
        return r


ENGINES = {"torch": Torch, "cuda": Cuda, "faiss": Faiss}


def gpu_mb() -> float:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return float(r.stdout.split()[0])


class PeakMemory:
    def __enter__(self):
        self.peak, self.stop = 0.0, False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self.stop:
            self.peak = max(self.peak, gpu_mb())
            time.sleep(0.03)

    def __exit__(self, *_):
        self.stop = True
        self.th.join()


def timed(call, seconds: float) -> dict:
    for _ in range(5):
        call()
    ms, t_end = [], time.time() + seconds
    while time.time() < t_end or len(ms) < 10:
        t0 = time.perf_counter()
        call()
        ms.append((time.perf_counter() - t0) * 1e3)
    return {"p50_ms": np.median(ms), "p95_ms": np.percentile(ms, 95), "runs": len(ms)}


def measure(engine: str, items: np.ndarray, q: np.ndarray, seconds: float) -> dict:
    """Timed from arrays in main memory to results in main memory.

    FAISS is called with NumPy arrays, so timing the others on the GPU alone would flatter them. Their GPU-only time is
    reported separately.
    """
    base = gpu_mb()
    with PeakMemory() as mem:
        e = ENGINES[engine](items, len(q))
        t = timed(lambda: e.host(e.search(e.put(q))), seconds)
        if engine != "faiss":
            u = e.put(q)
            t["gpu_only_p50_ms"] = timed(lambda: e.search(u), seconds)["p50_ms"]
    if len(q) == 1024:
        i, s = e.host(e.search(e.put(q)))
        np.savez(WORK / f"out_{engine}.npz", i=i, s=s)
    return {"qps": len(q) / t["p50_ms"] * 1e3, **t, "memory_mb": mem.peak - base}


def run(engine: str, seconds: float) -> None:
    items, users = data()
    out = {}
    for b in BATCHES:
        out[b] = measure(engine, items, np.concatenate([users] * (b // len(users) + 1))[:b], seconds)
        print(engine, b, {k: round(float(v), 2) for k, v in out[b].items()}, flush=True)
        if engine != "faiss":
            import torch

            torch.cuda.empty_cache()  # so the next batch size starts from the same memory
    (WORK / f"bench_{engine}.json").write_text(json.dumps(out, default=float))


def reference(items: np.ndarray, users: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    s = users @ items.T
    i = np.lexsort((np.broadcast_to(np.arange(s.shape[1]), s.shape), -s), axis=1)[:, :k]
    return i, np.take_along_axis(s, i, 1)


def check() -> dict:
    """Exactness, first on inputs where float32 sums have no rounding, then on the real vectors."""
    import torch

    sys.path.insert(0, str(HERE / "build"))
    import mfr_topk

    rng = np.random.default_rng(0)
    cases = []
    for n, d, b, k in [(50_000, 128, 512, 500), (105_542, 128, 300, 500), (4_097, 64, 65, 100), (4_096, 128, 64, 1000),
                       (100, 32, 3, 100), (20_000, 16, 1, 12), (30_000, 128, 1100, 12)]:
        # Small integers: every partial sum is exact, so all engines must agree bit for bit
        items = rng.integers(-8, 9, (n, d)).astype(np.float32)
        users = rng.integers(-8, 9, (b, d)).astype(np.float32)
        i, s = mfr_topk.TopKIndex(items, max_batch=1024).search(users, k)
        ri, rs = reference(items, users, k)
        ts = torch.topk(torch.from_numpy(users).cuda() @ torch.from_numpy(items).cuda().T, k, dim=1).values.cpu().numpy()
        cases.append({"n": n, "d": d, "batch": b, "k": k, "scores_equal_torch": bool((s == ts).all()),
                      "scores_equal_reference": bool((s == rs).all()), "indices_equal_reference": bool((i == ri).all())})
        print(cases[-1], flush=True)
    same = rng.normal(size=(10_000, 32)).astype(np.float32)
    same[:] = same[0]  # every score ties: only the index order decides
    i, _ = mfr_topk.TopKIndex(same).search(same[:4], 50)
    ties = bool((i == np.arange(50)).all())
    out = {"exact_cases": cases, "all_ties_ok": ties}
    if (ROOT / "data" / "candidates" / "full_test.npz").exists():
        items, users = data()
        i, s = mfr_topk.TopKIndex(items).search(users[:1024], K)
        ts, ti = (x.cpu().numpy() for x in torch.topk(torch.from_numpy(users[:1024]).cuda() @ torch.from_numpy(items).cuda().T,
                                                      K, dim=1))
        overlap = float(np.mean([len(np.intersect1d(a, b)) / K for a, b in zip(i, ti, strict=True)]))
        out["real_vectors"] = {"set_overlap_with_torch": overlap, "max_abs_score_difference": float(np.abs(s - ts).max())}
    ok = ties and all(all(v for kk, v in c.items() if kk.endswith(("torch", "reference"))) for c in cases)
    out["passed"] = ok
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "check.json").write_text(json.dumps(out))
    print(json.dumps(out.get("real_vectors")), "ties", ties, "PASSED" if ok else "FAILED")
    return out


def profile() -> None:
    """Where the time of one device-to-device search goes, and how close the scoring pass is to the hardware."""
    import torch

    sys.path.insert(0, str(HERE / "build"))
    import mfr_topk

    items, users = data()
    out = {}
    for b in (1, 64, 1024):
        index = mfr_topk.TopKIndex(items, max_batch=b)
        index.profile = True
        u = torch.from_numpy(users[:b]).cuda()
        i = torch.empty((b, K), dtype=torch.int32, device="cuda")
        s = torch.empty((b, K), dtype=torch.float32, device="cuda")
        runs, clocks = [], []
        for r in range(60):
            st = index.search_device(u.data_ptr(), b, K, i.data_ptr(), s.data_ptr())
            runs.append([st.sample_ms, st.score_ms, st.sort_ms, st.other_ms])
            if r % 20 == 19:
                clocks.append(float(subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                                                   capture_output=True, text=True).stdout))
        ms = dict(zip(("sample", "score", "sort", "other"), np.median(runs[5:], 0).tolist(), strict=True))
        blocks = -(-b // 64)
        out[b] = {"ms": ms, "score_share": ms["score"] / sum(ms.values()), "device_mb": index.device_bytes / 2**20,
                  "score_gflops": 2 * b * items.size / ms["score"] / 1e6,
                  "score_item_reads_gb_per_s": blocks * items.nbytes / ms["score"] / 1e6, "sm_clock_mhz": max(clocks)}
        print(b, json.dumps(out[b]), flush=True)
    (WORK / "profile.json").write_text(json.dumps(out))


def report() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from mfr.config import save_result

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    b = {e: json.loads((WORK / f"bench_{e}.json").read_text()) for e in ENGINES if (WORK / f"bench_{e}.json").exists()}
    ratio = {n: {e: b["cuda"][str(n)]["qps"] / b[e][str(n)]["qps"] for e in b if e != "cuda"} for n in BATCHES}
    items, _ = data()
    out = {"gpu": gpu, "items": len(items), "dim": items.shape[1], "k": K, "engines": b, "speedup_over": ratio,
           "check": json.loads((WORK / "check.json").read_text()), "profile": json.loads((WORK / "profile.json").read_text())}
    print(save_result("topk_kernel", out).read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "run", "profile", "report"])
    p.add_argument("--engine", choices=list(ENGINES))
    p.add_argument("--seconds", type=float, default=3)
    a = p.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check()["passed"] else 1)
    if a.cmd == "run":
        run(a.engine, a.seconds)
    elif a.cmd == "profile":
        profile()
    else:
        report()

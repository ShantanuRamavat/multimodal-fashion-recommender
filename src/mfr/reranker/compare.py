"""Compare the reranker versions on the same customers: quality, latency and cost.

The blend weight between ranker and reranker is chosen on the validation week and then fixed for the test week.

Usage: python -m mfr.reranker.compare
"""
import numpy as np
import torch

from mfr.config import DATA, MODELS, save_result
from mfr.eval import frozen
from mfr.reranker import data as RD
from mfr.reranker import student as ST

# Assumption, not a measurement: on-demand price of a small cloud GPU instance (AWS g4dn.xlarge, us-east-1).
GPU_USD_PER_HOUR = 0.526
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)


def cost_per_1k(mean_ms: float) -> float:
    """One GPU, one request at a time, fully used."""
    return mean_ms / 1e3 / 3600 * 1000 * GPU_USD_PER_HOUR


def ap(s: RD.RerankSet, score: np.ndarray) -> dict[str, np.ndarray]:
    return frozen.ranking_values(RD.reorder(s.items, score), s.truth)


def load_scores(name: str, window: str) -> tuple[RD.RerankSet, dict]:
    z = np.load(DATA / "reranker" / f"{name}_{window}.npz")
    s = RD.get(window, n=len(z["customers"]))
    assert (s.customers == z["customers"]).all()
    return s, {k: z[k] for k in z.files}


def main() -> None:
    vec = ST.content()
    m = ST.Student(vec.shape[1])
    m.load_state_dict(torch.load(MODELS / "student.pt", weights_only=True, map_location="cpu"))
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    out, test_vals = {"gpu_usd_per_hour_assumed": GPU_USD_PER_HOUR, "versions": {}}, {}
    for name in ("none", "zeroshot", "lora", "student"):
        scores = {}
        for win in ("val", "test"):
            s, z = load_scores("lora" if name in ("none", "student") else name, win)
            sc = s.scores if name == "none" else ST.predict(m, s, vec) if name == "student" else z["scores"]
            scores[win] = (s, sc, z)
        s, sc, _ = scores["val"]
        curve = [ap(s, RD.blend(s.scores, sc, w))["map12"].mean() for w in WEIGHTS] if name != "none" else [0]
        w = float(WEIGHTS[int(np.argmax(curve))])
        s, sc, z = scores["test"]
        vals = ap(s, RD.blend(s.scores, sc, w))
        test_vals[name] = vals
        rec = {"blend_weight": w, "customers": len(s.customers),
               **{k: frozen.bootstrap_ci(v) for k, v in vals.items()}}
        if name != "none":
            rec["alone"] = {k: frozen.bootstrap_ci(v) for k, v in ap(s, sc).items()}
        if name in ("zeroshot", "lora"):
            lat = z["latency_ms"]
        elif name == "student":
            lat = ST.latency(m, s, vec, "cuda" if torch.cuda.is_available() else "cpu")
            cpu = ST.latency(m, s, vec, "cpu")
            rec["cpu_latency_ms"] = {"p50": float(np.median(cpu)), "p95": float(np.percentile(cpu, 95))}
        else:
            lat = np.zeros(1)
        rec["latency_ms"] = {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean())}
        rec["usd_per_1k_requests"] = cost_per_1k(float(lat.mean()))
        out["versions"][name] = rec
    base = test_vals["none"]
    for name, v in test_vals.items():
        if name != "none":
            out["versions"][name]["vs_none"] = {k: frozen.paired_diff_ci(v[k], base[k]) for k in v}
    for a, b in (("lora", "zeroshot"), ("student", "lora")):
        out[f"{a}_vs_{b}"] = {k: frozen.paired_diff_ci(test_vals[a][k], test_vals[b][k]) for k in base}
    print(save_result("reranker_comparison", out).read_text())


if __name__ == "__main__":
    main()

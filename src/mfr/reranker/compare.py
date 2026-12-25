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
    s = RD.cached(window, len(z["customers"]))
    assert (s.customers == z["customers"]).all()
    return s, {k: z[k] for k in z.files}


def main() -> None:
    vec = ST.content()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def student(file: str) -> ST.Student:
        m = ST.Student(vec.shape[1])
        m.load_state_dict(torch.load(MODELS / f"{file}.pt", weights_only=True, map_location="cpu"))
        return m.to(dev).eval()

    names = [n for n in ("student", "student_hidden", "student_labels_only") if (MODELS / f"{n}.pt").exists()]
    nets = {n: student(n) for n in names}
    out, test_vals = {"gpu_usd_per_hour_assumed": GPU_USD_PER_HOUR, "versions": {}}, {}
    llms = [n for n in ("zeroshot", "lora", "lora_hidden") if (DATA / "reranker" / f"{n}_test.npz").exists()]
    for name in ("none", *llms, *names):
        m = nets.get(name)
        scores = {}
        for win in ("val", "test"):
            s, z = load_scores(name if name in llms else "lora", win)
            sc = s.scores if name == "none" else ST.predict(m, s, vec) if m else z["scores"]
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
        if name in llms:
            lat = z["latency_ms"]
        elif m:
            lat = ST.latency(m, s, vec, dev)
            cpu = ST.latency(m, s, vec, "cpu")
            rec["cpu_latency_ms"] = {"p50": float(np.median(cpu)), "p95": float(np.percentile(cpu, 95))}
        else:
            lat = np.zeros(1)
        rec["latency_ms"] = {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean())}
        rec["usd_per_1k_requests"] = cost_per_1k(float(lat.mean()))
        out["versions"][name] = rec
    # The student is cheap enough to score every test customer, which gives a much tighter interval
    s = RD.get("test")
    everyone = {"none": ap(s, s.scores)}
    for name, m in nets.items():
        w = out["versions"][name]["blend_weight"]
        everyone[name] = ap(s, RD.blend(s.scores, ST.predict(m.to(dev), s, vec), w))
    out["all_test_customers"] = {f"{a} - {b}": {k: frozen.paired_diff_ci(everyone[a][k], everyone[b][k]) for k in everyone[a]}
                                 for a, b in (*((n, "none") for n in names),
                                              *((n, "student_labels_only") for n in names[:-1]))}
    base = test_vals["none"]
    for name, v in test_vals.items():
        if name != "none":
            out["versions"][name]["vs_none"] = {k: frozen.paired_diff_ci(v[k], base[k]) for k in v}
    pairs = [("lora_hidden", "lora")] if "lora_hidden" in llms else []
    for a, b in (*pairs, ("lora", "zeroshot"), ("student", "lora"), ("student", "student_labels_only")):
        out[f"{a}_vs_{b}"] = {k: frozen.paired_diff_ci(test_vals[a][k], test_vals[b][k]) for k in base}
    print(save_result("reranker_comparison", out).read_text())


if __name__ == "__main__":
    main()

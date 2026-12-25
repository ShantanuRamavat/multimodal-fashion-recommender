"""Small transformer distilled from the tuned language model.

It sees the same request (history plus 50 ranked candidates) as product vectors instead of text, so one forward pass
is a few hundred thousand multiplications per candidate rather than billions.

Usage: python -m mfr.reranker.student --teacher teacher
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mfr.config import DATA, EMB, MODELS
from mfr.reranker import data as RD


class Student(nn.Module):
    def __init__(self, in_dim: int = 1024, dim: int = 96, layers: int = 2, heads: int = 4):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.rank = nn.Embedding(50, dim)
        self.gap = nn.Embedding(12, dim)
        self.kind = nn.Embedding(2, dim)
        self.score = nn.Linear(1, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 3, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(dim, 1)

    def forward(self, hist, hist_pad, gap, cand, ranker_z):
        k = cand.shape[1]
        h = self.item(hist) + self.gap(gap) + self.kind.weight[0]
        c = self.item(cand) + self.rank.weight[:k] + self.score(ranker_z[..., None]) + self.kind.weight[1]
        pad = torch.cat([hist_pad, torch.zeros(cand.shape[:2], dtype=torch.bool, device=cand.device)], 1)
        return self.out(self.enc(torch.cat([h, c], 1), src_key_padding_mask=pad))[:, -k:, 0]


def content() -> np.ndarray:
    return np.concatenate([np.load(EMB / "image.npy"), np.load(EMB / "text.npy")], 1)


def inputs(s: RD.RerankSet, vec: np.ndarray, rows, dev: str) -> tuple:
    hist, days, items = s.hist_items[rows], s.hist_days[rows], s.items[rows]
    z = s.scores[rows]
    z = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-6)
    gap = np.minimum(np.log2(np.maximum(s.asof - days, 0) + 1).astype(np.int64), 11)
    t = lambda x: torch.from_numpy(x).to(dev)  # noqa: E731
    return (t(vec[np.maximum(hist - 1, 0)].astype(np.float32)), t(hist == 0), t(gap),
            t(vec[items].astype(np.float32)), t(z.astype(np.float32)))


def fit(s: RD.RerankSet, teacher: np.ndarray | None, vec: np.ndarray, epochs: int = 12, alpha: float = 0.7,
        batch: int = 64, lr: float = 1e-3, seed: int = 0) -> Student:
    """alpha weights the teacher's distribution, 1 - alpha the real purchases. teacher=None trains on labels only."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Student(vec.shape[1]).to(dev)
    n = len(s.customers)
    steps = epochs * (n // batch)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    rng = np.random.default_rng(seed)
    y = torch.from_numpy(s.labels.astype(np.float32)).to(dev)
    has = y.sum(1) > 0
    tt = None if teacher is None else torch.from_numpy(teacher).to(dev)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n - batch + 1, batch):
            r = perm[i:i + batch]
            logp = torch.log_softmax(m(*inputs(s, vec, r, dev)), 1)
            rt = torch.from_numpy(r).to(dev)
            hard = -(logp * y[rt] / y[rt].sum(1, keepdim=True).clamp(min=1)).sum(1)
            loss = (hard * has[rt]).sum() / has[rt].sum().clamp(min=1)
            if tt is not None:
                soft = F.kl_div(logp, torch.softmax(tt[rt], 1), reduction="batchmean")
                loss = alpha * soft + (1 - alpha) * loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
    return m.eval()


@torch.inference_mode()
def predict(m: Student, s: RD.RerankSet, vec: np.ndarray, batch: int = 256) -> np.ndarray:
    dev = next(m.parameters()).device
    return np.concatenate([m(*inputs(s, vec, np.arange(i, min(i + batch, len(s.customers))), dev)).cpu().numpy()
                           for i in range(0, len(s.customers), batch)])


@torch.inference_mode()
def latency(m: Student, s: RD.RerankSet, vec: np.ndarray, dev: str, n: int = 500) -> np.ndarray:
    """Single-request latency in ms, including input assembly."""
    m = m.to(dev)
    out = []
    for r in range(n):
        t0 = time.perf_counter()
        m(*inputs(s, vec, np.array([r % len(s.customers)]), dev)).cpu()
        out.append((time.perf_counter() - t0) * 1e3)
    return np.array(out[20:])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="teacher", help="file under data/reranker with scores for rank_train customers")
    p.add_argument("--out", default="student", help="name of the distilled model")
    a = p.parse_args()
    z = np.load(DATA / "reranker" / f"{a.teacher}.npz")
    s = RD.cached("rank_train", len(z["customers"]), 23)
    assert (s.customers == z["customers"]).all()
    ok = np.isfinite(z["scores"]).all(1)
    vec = content()
    print(f"distilling from {ok.sum()} scored requests", flush=True)
    cut = RD.RerankSet(**{**s.__dict__, **{k: getattr(s, k)[ok] for k in
                                          ("customers", "items", "scores", "labels", "hist_items", "hist_days", "age")}})
    m = fit(cut, z["scores"][ok], vec)
    torch.save(m.state_dict(), MODELS / f"{a.out}.pt")
    # Control: same requests and network, purchases only. The gap between the two is what the language model taught.
    if a.out == "student":
        torch.save(fit(cut, None, vec).state_dict(), MODELS / "student_labels_only.pt")
    print(f"student parameters: {sum(x.numel() for x in m.parameters()):,}")


if __name__ == "__main__":
    main()

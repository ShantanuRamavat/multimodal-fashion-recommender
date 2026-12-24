"""Sequence transformer over purchase histories.

Usage: python -m mfr.ranking.sequence            # trains A and B, scores every exported candidate file
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mfr.config import EMB, FP16, MODELS, RANK_START, VAL_START, WINDOWS
from mfr.data import load
from mfr.retrieval.data import META, item_meta
from mfr.retrieval.train import CAND


class SeqModel(nn.Module):
    def __init__(self, n_items: int, meta_sizes: list[int], image, text, meta, dim: int = 128, layers: int = 2,
                 heads: int = 4, max_len: int = 40, dropout: float = 0.15):
        super().__init__()
        self.dim, self.max_len, self.n = dim, max_len, n_items
        self.id = nn.Embedding(n_items, dim)
        nn.init.normal_(self.id.weight, std=0.02)
        self.meta = nn.ModuleList([nn.Embedding(s, dim) for s in meta_sizes])
        for m in self.meta:
            nn.init.normal_(m.weight, std=0.02)
        self.content = nn.Linear(image.shape[1] + text.shape[1], dim)
        for k, v in (("image", image), ("text", text), ("meta_idx", meta)):
            self.register_buffer(k, v, persistent=False)
        self.pos = nn.Embedding(max_len, dim)
        self.gap = nn.Embedding(12, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def item(self, idx: torch.Tensor) -> torch.Tensor:
        m = self.meta_idx[idx]
        x = self.id(idx) + self.content(torch.cat([self.image[idx], self.text[idx]], -1).float())
        for i, e in enumerate(self.meta):
            x = x + e(m[..., i])
        return x

    def forward(self, seq: torch.Tensor, ahead: torch.Tensor) -> torch.Tensor:
        """seq holds item ids + 1 (0 = padding). `ahead` is the days from each purchase to the moment predicted for."""
        L = seq.shape[1]
        gap = torch.log2(ahead.clamp(min=0).float() + 1).long().clamp(max=11)
        x = self.item((seq - 1).clamp(min=0)) + self.pos.weight[-L:] + self.gap(gap)
        causal = torch.ones(L, L, dtype=torch.bool, device=seq.device).triu(1)
        pad = seq == 0
        pad[:, -1] = False  # keep at least one visible position so attention stays finite
        h = self.enc(self.drop(x), mask=causal, src_key_padding_mask=pad)
        return self.norm(h)


def build(dev: str) -> SeqModel:
    arts = load.articles()
    meta, sizes = item_meta(arts)
    assert len(sizes) == len(META)
    t = lambda x: torch.from_numpy(x).to(dev)  # noqa: E731
    return SeqModel(arts.height, sizes, t(np.load(EMB / "image.npy")), t(np.load(EMB / "text.npy")), t(meta)).to(dev)


def fit(model: SeqModel, end: int, steps: int, lr: float, seed: int = 0, batch: int = 384, n_pos: int = 4096,
        n_neg: int = 4096, half_life_days: float = 42) -> None:
    """Next-purchase-day prediction.

    Targets come from the next *day* with a purchase, not the next row: items in one basket share a date, and
    predicting them from each other would teach the model something it can't use a week ahead.
    """
    dev = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    hist = load.history(end)
    n_h = hist.hi - hist.lo
    last_day = np.where(n_h > 0, hist.days[np.maximum(hist.hi - 1, 0)], -1)
    pool = np.flatnonzero((n_h >= 2) & (last_day >= end - 182))
    p = 0.5 ** ((end - last_day[pool]) / half_life_days)
    p /= p.sum()
    recent = load.item_counts(end, model.n, end - 28).astype(np.float64)
    q = 0.8 * (recent / recent.sum()) + 0.2 / model.n
    qt = torch.from_numpy(q).to(dev)
    log_q = torch.log(qt * n_neg).float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    draws = rng.choice(pool, size=(steps, batch), p=p)
    model.train()
    t0, run = time.time(), []
    L = model.max_len
    for step in range(steps):
        items, days = hist.last(draws[step], L + 4)
        # target for position t: a random item from the next distinct purchase day
        nxt = np.full(items.shape, -1, np.int64)
        for t in range(items.shape[1] - 2, -1, -1):
            later = days[:, t + 1] > days[:, t]
            nxt[:, t] = np.where(later, t + 1, nxt[:, t + 1])
        jump = nxt + rng.integers(0, 3, nxt.shape)
        jump = np.minimum(jump, items.shape[1] - 1)
        same = np.take_along_axis(days, np.maximum(jump, 0), 1) == np.take_along_axis(days, np.maximum(nxt, 0), 1)
        tgt = np.where(same, jump, nxt)
        valid = (nxt >= 0) & (items > 0)
        tday = np.take_along_axis(days, np.maximum(tgt, 0), 1)
        w = np.where(valid, 0.5 ** ((end - tday) / half_life_days), 0)[:, :L]
        flat = w.ravel() / w.sum()
        m = min(n_pos, int((flat > 0).sum()))
        pick = np.unique(rng.choice(len(flat), m, p=flat))
        b_idx, t_idx = np.divmod(pick, L)
        target = np.take_along_axis(items, np.maximum(tgt, 0), 1)[:, :L][b_idx, t_idx] - 1
        ahead = np.where(valid, tday - days, 1)[:, :L]
        s = torch.from_numpy(items[:, :L].astype(np.int64)).to(dev)
        a = torch.from_numpy(ahead.astype(np.int64)).to(dev)
        target = torch.from_numpy(target.astype(np.int64)).to(dev)
        neg = torch.multinomial(qt.float(), n_neg, replacement=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=FP16 and dev.type == "cuda"):
            h = model(s, a)
        h = h[torch.from_numpy(b_idx).to(dev), torch.from_numpy(t_idx).to(dev)].float()
        pos_v, neg_v = model.item(target), model.item(neg)
        # logQ applies to sampled negatives and to the positive, which is also drawn from recent popularity
        pos_s = (h * pos_v).sum(1) * model.scale / model.dim ** 0.5 - log_q[target]
        neg_s = h @ neg_v.T * model.scale / model.dim ** 0.5 - log_q[neg][None]
        neg_s = neg_s.masked_fill(target[:, None] == neg[None], -1e4)
        loss = F.cross_entropy(torch.cat([pos_s[:, None], neg_s], 1), torch.zeros(len(target), dtype=torch.long, device=dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(loss.detach())
        if step % 250 == 249 or step == steps - 1:
            print(f"seq step {step + 1}/{steps} loss {torch.stack(run).mean():.4f} {time.time() - t0:.0f}s", flush=True)
            run = []
    model.eval()


@torch.inference_mode()
def score(model: SeqModel, hist, cust: np.ndarray, items: np.ndarray, asof: int, batch: int = 1024) -> np.ndarray:
    """Scores for candidate items [N, K]. Predicts for a point three days into the window."""
    dev = next(model.parameters()).device
    vec = torch.cat([model.item(i) for i in torch.arange(model.n, device=dev).split(8192)])
    out = np.zeros(items.shape, np.float32)
    for s in range(0, len(cust), batch):
        seq, days = hist.last(cust[s:s + batch], model.max_len)
        ahead = np.zeros_like(days, dtype=np.int64)
        ahead[:, :-1] = np.maximum(days[:, 1:] - days[:, :-1], 0)
        ahead[:, -1] = asof + 3 - days[:, -1]
        h = model(torch.from_numpy(seq.astype(np.int64)).to(dev), torch.from_numpy(ahead).to(dev))[:, -1]
        it = torch.from_numpy(items[s:s + batch].astype(np.int64)).to(dev)
        out[s:s + batch] = torch.einsum("bd,bkd->bk", h, vec[it]).cpu().numpy() / model.dim ** 0.5
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--source", default="hybrid", help="name of the candidate files to score")
    p.add_argument("--score-only", action="store_true", help="use the saved checkpoints")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = build(dev)

    def checkpoint(name: str, *args, **kw) -> None:
        if a.score_only:
            model.load_state_dict(torch.load(MODELS / name, weights_only=True, map_location="cpu"))
            model.eval()
        else:
            fit(model, *args, **kw)
            torch.save(model.state_dict(), MODELS / name)

    checkpoint("seq_A.pt", RANK_START, a.steps, 1e-3)
    export(model, a.source, "rank_train")
    checkpoint("seq_B.pt", VAL_START, max(a.steps // 8, 1), 3e-4, seed=1)
    for w in ("val", "test"):
        export(model, a.source, w)


def export(model: SeqModel, source: str, window: str) -> None:
    c = np.load(CAND / f"{source}_{window}.npz")
    asof = WINDOWS[window][0]
    np.save(CAND / f"{source}_{window}_seq.npy", score(model, load.history(asof), c["customers"], c["items"], asof))


if __name__ == "__main__":
    main()

"""Train, evaluate and export the two-tower model.

Usage:
    python -m mfr.retrieval.train --name full
    python -m mfr.retrieval.train --name no_image --ablate image
"""
import argparse
import time

import numpy as np
import torch

from mfr.config import DATA, MODELS, RANK_START, VAL_START, WINDOWS, save_result
from mfr.data import load
from mfr.eval import frozen
from mfr.retrieval import data as D
from mfr.retrieval.model import TowerConfig, TwoTower, sampled_softmax

CAND = DATA / "candidates"


class Trainer:
    def __init__(self, cfg: TowerConfig, end: int, extra_meta: np.ndarray | None = None, seed: int = 0):
        """`end` is the first day the trainer may not see, for labels or for history."""
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg, self.end = cfg, end
        arts, cust = load.articles(), load.customers()
        self.n = arts.height
        emb = D.load_embeddings(arts)
        meta, sizes = D.item_meta(arts)
        if extra_meta is not None:  # attributes read from photos replace the catalogue fields
            meta, sizes = extra_meta, [int(extra_meta[:, i].max()) + 1 for i in range(extra_meta.shape[1])]
        t = lambda x: torch.from_numpy(x).to(self.dev)  # noqa: E731
        self.model = TwoTower(cfg, self.n, sizes, t(emb["image"]), t(emb["text"]), t(meta)).to(self.dev)
        self.age = D.customer_groups(cust)
        self.hist = load.history(end)
        self.opt = None

    def user_inputs(self, hist, cust, asof):
        items, days = hist.last(cust, self.cfg.hist_len)
        t = lambda x: torch.from_numpy(x).to(self.dev)  # noqa: E731
        items = t(items.astype(np.int64))
        gap = self.model.gap_bucket(asof - t(days.astype(np.int64)))
        month = torch.full((len(cust),), D.season(asof), device=self.dev)
        return items, gap, t(self.age[cust]), month

    def fit(self, n_weeks: int, epochs: float, batch: int = 4096, extra_neg: int = 4096, lr: float = 1e-3,
            half_life: float = 13, log=print) -> None:
        cfg, dev, model = self.cfg, self.dev, self.model
        starts = [self.end - 7 * (i + 1) for i in range(n_weeks)]
        weeks = [D.week(s, self.n) for s in starts]
        hists = [self.hist.before(s) for s in starts]
        states = [(torch.from_numpy(w.state).to(dev), torch.from_numpy(w.new).to(dev)) for w in weeks]
        perms = [self.rng.permutation(len(w.item)) for w in weeks]
        ptr = [0] * n_weeks
        w_prob = np.array([len(w.item) * 0.5 ** (i / half_life) for i, w in enumerate(weeks)])
        steps = int(epochs * w_prob.sum() / batch)
        w_prob /= w_prob.sum()
        logq = []
        for w in weeks:
            q = batch * w.freq + extra_neg / self.n if cfg.logq else np.ones(self.n)
            logq.append(torch.from_numpy(np.log(q).astype(np.float32)).to(dev))
        bought = []
        for w in weeks:
            order = np.lexsort((w.item, w.cust))
            uc, cnt = np.unique(w.cust, return_counts=True)
            bought.append((w.item[order], np.concatenate([[0], np.cumsum(cnt)]), np.searchsorted(uc, w.cust)))
        sparse = [p for n, p in model.named_parameters() if n == "items.id.weight"]
        dense = [p for n, p in model.named_parameters() if n != "items.id.weight"]
        self.opt = torch.optim.AdamW([{"params": dense, "weight_decay": 1e-4}, {"params": sparse, "weight_decay": 0}],
                                     lr=lr, fused=dev == "cuda")
        sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, lr, total_steps=steps + 1, pct_start=0.1)
        model.train()
        t0, run = time.time(), []
        for step in range(steps):
            k = self.rng.choice(n_weeks, p=w_prob)
            w = weeks[k]
            if ptr[k] + batch > len(perms[k]):
                perms[k], ptr[k] = self.rng.permutation(len(w.item)), 0
            rows = perms[k][ptr[k]:ptr[k] + batch]
            ptr[k] += batch
            b = len(rows)
            items, gap, age, month = self.user_inputs(hists[k], w.cust[rows], w.start)
            pos = torch.from_numpy(w.item[rows].astype(np.int64)).to(dev)
            neg = torch.randint(self.n, (extra_neg,), device=dev)
            allv = torch.cat([(items - 1).clamp(min=0).flatten(), pos, neg])
            uniq, inv = torch.unique(allv, return_inverse=True)
            vec = model.items(uniq, *states[k])
            L = cfg.hist_len
            hist_vec = vec[inv[:b * L]].view(b, L, -1)
            user = model.user(hist_vec, items > 0, gap, age, month)
            cand = torch.nn.functional.normalize(vec[inv[b * L:]], dim=1)
            # sorted (row, item) keys of everything these customers bought this week
            it, off, cpos = bought[k]
            cp = cpos[rows]
            cnt = off[cp + 1] - off[cp]
            r = np.repeat(np.arange(b), cnt)
            j = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(off[cp], cnt)
            key = torch.from_numpy(r.astype(np.int64) * self.n + it[j]).to(dev)
            loss = sampled_softmax(user, cand[:b], pos, neg, cand[b:], logq[k], key, self.n, cfg.temperature)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense, 5.0)
            self.opt.step()
            sched.step()
            run.append(loss.detach())
            if step % 200 == 199 or step == steps - 1:
                log(f"step {step + 1}/{steps} loss {torch.stack(run).mean():.4f} {time.time() - t0:.0f}s", flush=True)
                run = []
        model.eval()

    @torch.inference_mode()
    def item_matrix(self, asof: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (raw vectors used for histories, unit vectors used for scoring)."""
        state, new = D.item_state(asof, self.n)
        state, new = torch.from_numpy(state).to(self.dev), torch.from_numpy(new).to(self.dev)
        idx = torch.arange(self.n, device=self.dev)
        raw = torch.cat([self.model.items(i, state, new) for i in idx.split(8192)])
        return raw, torch.nn.functional.normalize(raw, dim=1)

    @torch.inference_mode()
    def user_matrix(self, cust: np.ndarray, asof: int, raw: torch.Tensor, hist=None) -> torch.Tensor:
        hist = hist or load.history(asof)
        out = []
        for s in range(0, len(cust), 4096):
            items, gap, age, month = self.user_inputs(hist, cust[s:s + 4096], asof)
            out.append(self.model.user(raw[(items - 1).clamp(min=0)], items > 0, gap, age, month))
        return torch.cat(out)

    def save(self, name: str) -> None:
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": self.cfg.to_dict(), "end": self.end, "state": self.model.state_dict()},
                   MODELS / f"two_tower_{name}.pt")

    def restore(self, name: str) -> None:
        self.model.load_state_dict(torch.load(MODELS / f"two_tower_{name}.pt", weights_only=True, map_location="cpu")["state"])
        self.model.eval()


@torch.inference_mode()
def top_k(user: torch.Tensor, item: torch.Tensor, k: int = 500, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    s_out, i_out = [], []
    for u in user.split(batch):
        s, i = torch.topk(u @ item.T, k, dim=1)
        s_out.append(s.cpu())
        i_out.append(i.int().cpu())
    return torch.cat(i_out).numpy(), torch.cat(s_out).numpy()


ABLATIONS = {"image": {"use_image": False}, "text": {"use_text": False}, "meta": {"use_meta": False},
             "history": {"use_history": False}, "id": {"use_id": False}, "logq": {"logq": False},
             "id_dropout": {"id_dropout": 0.0}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--ablate", nargs="*", default=[], choices=list(ABLATIONS))
    p.add_argument("--weeks", type=int, default=26)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--windows", nargs="*", default=["val"], choices=list(WINDOWS))
    p.add_argument("--export", action="store_true", help="save candidates for the ranking stage")
    p.add_argument("--extracted-attributes", action="store_true", help="use photo-extracted attributes as metadata")
    a = p.parse_args()
    kw = {}
    for x in a.ablate:
        kw.update(ABLATIONS[x])
    extra = np.load(DATA / "emb" / "extracted_meta.npy") if a.extracted_attributes else None
    cfg = TowerConfig(**kw)

    t0 = time.time()
    # Checkpoint A never sees the ranker's label week, so its scores there are honest training features.
    # Checkpoint B continues A for one more week, exactly like a scheduled retrain.
    tr = Trainer(cfg, RANK_START, extra)
    tr.fit(a.weeks, a.epochs)
    tr.save(f"{a.name}_A")
    if "rank_train" in a.windows:
        evaluate(tr, a.name, "rank_train", a.export)
    tr.end = VAL_START
    tr.hist = load.history(VAL_START)
    tr.fit(4, 1.0, lr=3e-4)
    tr.save(f"{a.name}_B")
    train_s = time.time() - t0
    for w in a.windows:
        if w != "rank_train":
            rep = evaluate(tr, a.name, w, a.export)
            save_result(f"retrieval_{a.name}_{w}", {"config": cfg.to_dict(), "weeks": a.weeks, "epochs": a.epochs,
                                                    "train_seconds": train_s, "metrics": rep})


def evaluate(tr: Trainer, name: str, window: str, export: bool) -> dict:
    start, end = WINDOWS[window]
    truth = load.truth(start, end)
    raw, unit = tr.item_matrix(start)
    user = tr.user_matrix(truth.customers, start, raw)
    ids, scores = top_k(user, unit)
    prior = load.item_counts(start, tr.n)
    rep = frozen.retrieval_report(ids, truth, prior)
    print(name, window, {k: round(v["mean"], 4) for k, v in rep.items()}, flush=True)
    if export:
        CAND.mkdir(parents=True, exist_ok=True)
        np.savez(CAND / f"{name}_{window}.npz", customers=truth.customers, items=ids, scores=scores,
                 user=user.half().cpu().numpy(), item_vectors=unit.half().cpu().numpy())
    return rep


if __name__ == "__main__":
    main()

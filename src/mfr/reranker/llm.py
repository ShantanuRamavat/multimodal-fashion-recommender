"""Language model reranker: zero-shot scoring, QLoRA tuning and teacher scores for distillation.

Usage:
    python -m mfr.reranker.llm bench                      # tokens/s and latency on this GPU
    python -m mfr.reranker.llm train --n 3000
    python -m mfr.reranker.llm prepare --window test --n 2000   # optional: saves the sample, so scoring needs less memory
    python -m mfr.reranker.llm score --window test --n 2000 [--adapter]
    python -m mfr.reranker.llm probe                      # does the tuned model read products or positions?
"""
import argparse
import json
import time

import numpy as np
import torch

from mfr.config import DATA, FP16, MODELS, save_result
from mfr.data import load
from mfr.reranker import data as RD
from mfr.reranker.prompt import ItemText, build

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0
ADAPTER = MODELS / "reranker_lora"
HIDDEN = MODELS / "reranker_lora_hidden"  # tuned and scored with the ranker's order hidden
SCORES = DATA / "reranker"


class Reranker(torch.nn.Module):
    """Causal LM that returns logit(yes) - logit(no) at the end of every candidate line."""

    def __init__(self, train: bool = False, adapter: bool = False, four_bit: bool = True, path=ADAPTER):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tok = AutoTokenizer.from_pretrained(MODEL)
        dtype = torch.float16 if FP16 else torch.float32
        kw = {"dtype": dtype, "attn_implementation": "sdpa", "device_map": {"": 0}}
        if four_bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True)
        lm = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
        yes = self.tok(" yes", add_special_tokens=False)["input_ids"][0]
        no = self.tok(" no", add_special_tokens=False)["input_ids"][0]
        w = lm.get_output_embeddings().weight.detach()
        self.register_buffer("direction", (w[yes].float() - w[no].float()), persistent=False)
        if train:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            lm = prepare_model_for_kbit_training(lm, use_gradient_checkpointing=True,
                                                 gradient_checkpointing_kwargs={"use_reentrant": False})
            lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
            self.body = lm.base_model.model.model
        elif adapter:
            from peft import PeftModel

            lm = PeftModel.from_pretrained(lm, str(path))
            if not four_bit:
                lm = lm.merge_and_unload()
                self.body = lm.model
            else:
                self.body = lm.base_model.model.model
        else:
            self.body = lm.model
        self.lm = lm

    def forward(self, ids: list[int], ends: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], device="cuda")
        h = self.body(input_ids=x, use_cache=False).last_hidden_state[0, ends]
        return h.float() @ self.direction


def prompts(model: Reranker, s: RD.RerankSet, text: ItemText, rows, pick=None):
    for r in rows:
        c = s.items[r] if pick is None else s.items[r][pick(r)]
        yield r, *build(model.tok, text, s.hist_items[r], s.hist_days[r], s.age[r], s.asof, c)


@torch.inference_mode()
def score(model: Reranker, s: RD.RerankSet, part=None, warmup: int = 5, shuffle: bool = False) -> dict:
    """One request at a time, which is what a real-time call sees. Returns scores and latencies in ms.

    `part` is a file for partial results: an interrupted run picks up where it stopped.
    `shuffle` hides the ranker's order from the model. Scores are still returned in the order of `s.items`.
    """
    perm = np.tile(np.arange(s.items.shape[1]), (len(s.items), 1))
    if shuffle:
        perm = np.random.default_rng(0).permuted(perm, axis=1)
    text = ItemText.from_articles(load.articles())
    model.eval()
    out = np.full(s.items.shape, np.nan, np.float32)
    lat, toks = [], []
    if part and part.exists():
        z = np.load(part)
        assert (z["customers"] == s.customers).all()
        lat, toks = z["latency_ms"].tolist(), z["tokens"].tolist()
        out[:len(toks)] = z["scores"][:len(toks)]
    first = len(toks)
    for _, ids, ends in prompts(model, s, text, range(min(warmup, len(s.customers))), perm.__getitem__):
        model(ids, ends)  # not timed
    t_begin = time.time()
    for r, ids, ends in prompts(model, s, text, range(first, len(s.customers)), perm.__getitem__):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=FP16):
            out[r, perm[r]] = model(ids, ends).cpu().numpy()
        lat.append((time.perf_counter() - t0) * 1e3)
        toks.append(len(ids))
        if r % 100 == 99:
            print(f"scored {r + 1}/{len(s.customers)} {time.time() - t_begin:.0f}s", flush=True)
            if part:
                np.savez(part, customers=s.customers, scores=out, latency_ms=np.array(lat), tokens=np.array(toks))
    return {"scores": out, "latency_ms": np.array(lat), "tokens": np.array(toks)}


def train(n: int, n_cand: int, lr: float, accum: int, epochs: int = 1, hide_order: bool = False) -> None:
    path = HIDDEN if hide_order else ADAPTER
    s = RD.get("rank_train", n=n, need_positive=True, seed=11)
    text = ItemText.from_articles(load.articles())
    model = Reranker(train=True)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(s.customers)} customers, {sum(p.numel() for p in params) / 1e6:.2f}M trainable", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * len(s.customers) // accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=FP16)
    rng = np.random.default_rng(0)

    def pick(r):
        """All bought items plus the ranker's hardest negatives, in ranker order unless it is hidden.

        Shown the ranker's order, the model learns to copy position and ignores the products (see `probe`).
        """
        pos = np.flatnonzero(s.labels[r])[:n_cand // 2]
        neg = np.flatnonzero(~s.labels[r])
        hard = neg[: n_cand * 2]
        chosen = rng.choice(hard, n_cand - len(pos), replace=False)
        idx = np.concatenate([pos, chosen])
        return rng.permutation(idx) if hide_order else np.sort(idx)

    model.train()
    t0, run = time.time(), []
    log = []
    for ep in range(epochs):
        order = rng.permutation(len(s.customers))
        for i, r in enumerate(order):
            idx = pick(r)
            c = s.items[r][idx]
            ids, ends = build(model.tok, text, s.hist_items[r], s.hist_days[r], s.age[r], s.asof, c)
            y = torch.from_numpy(s.labels[r][idx].astype(np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.float16, enabled=FP16):
                sc = model(ids, ends)
            # Listwise softmax over the candidates, with equal weight on each bought item
            loss = -(torch.log_softmax(sc, 0) * y / y.sum()).sum()
            scaler.scale(loss / accum).backward()
            run.append(loss.item())
            if i % accum == accum - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if i % 100 == 99:
                log.append({"seen": ep * len(order) + i + 1, "loss": float(np.mean(run)), "s": time.time() - t0})
                print(log[-1], f"mem {torch.cuda.max_memory_allocated() / 1e9:.2f}GB", flush=True)
                run = []
            if i % 500 == 499:
                model.lm.save_pretrained(str(path))
    model.lm.save_pretrained(str(path))
    (path / "train_log.json").write_text(json.dumps({"n": len(s.customers), "n_cand": n_cand, "lr": lr, "log": log}))


def rank_corr(score: np.ndarray, order: np.ndarray) -> float:
    """Median over requests of the Spearman correlation between a score and being early in `order`."""
    ranks = np.argsort(np.argsort(-score, 1), 1)
    return float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(ranks, order, strict=True)]))


def probe(n: int = 200) -> dict:
    """Score validation requests with the candidates shuffled and compare with the same requests in ranker order."""
    from dataclasses import replace

    from mfr.eval import frozen

    z = np.load(SCORES / "lora_val.npz")
    s = RD.cached("val", len(z["customers"]))
    cut = {k: getattr(s, k)[:n] for k in ("customers", "items", "scores", "labels", "hist_items", "hist_days", "age")}
    s = replace(s, **cut, truth=RD.subset(s.truth, s.customers[:n]))
    r = score(Reranker(adapter=True), s, shuffle=True)
    shown = np.empty(s.items.shape, int)  # position in the shuffled prompt of each candidate
    perm = np.random.default_rng(0).permuted(np.tile(np.arange(s.items.shape[1]), (n, 1)), axis=1)
    np.put_along_axis(shown, perm, np.arange(s.items.shape[1])[None], 1)
    ranker = np.tile(np.arange(s.items.shape[1]), (n, 1))
    m = {k: frozen.ranking_values(RD.reorder(s.items, v), s.truth)["map12"] for k, v in (
        ("ranker", s.scores), ("tuned_in_ranker_order", z["scores"][:n]), ("tuned_shuffled", r["scores"]),
        ("random_order", np.random.default_rng(1).random(s.items.shape)))}
    return {"requests": n, "window": "val", "map12": {k: frozen.bootstrap_ci(v) for k, v in m.items()},
            "tuned_shuffled_minus_random": frozen.paired_diff_ci(m["tuned_shuffled"], m["random_order"]),
            "rank_correlation": {"ranker_order_shown__with_position": rank_corr(z["scores"][:n], ranker),
                                 "shuffled__with_position_shown": rank_corr(r["scores"], shown),
                                 "shuffled__with_ranker_order": rank_corr(r["scores"], ranker)}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bench", "train", "prepare", "score", "probe"])
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--n-cand", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--window", default="test")
    p.add_argument("--adapter", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--hide-order", action="store_true", help="shuffle candidates, so the model has to read the products")
    p.add_argument("--name")
    a = p.parse_args()
    SCORES.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        train(a.n, a.n_cand, a.lr, a.accum, hide_order=a.hide_order)
        return
    if a.cmd == "probe":
        print(save_result("reranker_order_probe", probe()).read_text())
        return
    if a.cmd == "bench":
        r = score(Reranker(), RD.get("val", n=25))
        print({"p50_ms": float(np.median(r["latency_ms"])), "p95_ms": float(np.percentile(r["latency_ms"], 95)),
               "tokens": float(r["tokens"].mean()), "mem_gb": torch.cuda.max_memory_allocated() / 1e9}, flush=True)
        return
    s = RD.cached(a.window, a.n, a.seed)
    if a.cmd == "prepare":
        return
    name = a.name or f"{'lora' if a.adapter else 'zeroshot'}{'_hidden' if a.hide_order else ''}_{a.window}"
    part = SCORES / f"{name}.part.npz"
    r = score(Reranker(adapter=a.adapter, path=HIDDEN if a.hide_order else ADAPTER), s, part, shuffle=a.hide_order)
    np.savez(SCORES / f"{name}.npz", customers=s.customers, **r)
    part.unlink(missing_ok=True)
    print(name, "p50", np.median(r["latency_ms"]), "p95", np.percentile(r["latency_ms"], 95))


if __name__ == "__main__":
    main()

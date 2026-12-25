"""Vision-language attribute extractor: photo in, JSON with colour, pattern and garment type out.

Usage:
    python -m mfr.attributes.vlm bench
    python -m mfr.attributes.vlm train --n 12000
    python -m mfr.attributes.vlm eval --n 1500 [--adapter]
    python -m mfr.attributes.vlm extract --adapter        # every article the recommender needs
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from mfr.attributes import schema as S
from mfr.attributes.grammar import Grammar, decode
from mfr.config import EMB, FP16, MODELS
from mfr.data import load
from mfr.data.images import ImagePack

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"  # Apache-2.0
ADAPTER = MODELS / "vlm_lora"
SHORT = "Return JSON with the color, pattern and garment_type of the main product."


def long_prompt(sc: S.Schema) -> str:
    """The zero-shot model is told every allowed value; the tuned model has learned them."""
    opts = "\n".join(f"{k}: one of {', '.join(v)}" for k, v in sc.values.items())
    # No real values here: a small model repeats them as its answer
    ex = json.dumps({k: "..." for k in sc.values})
    return f"{SHORT}\nAllowed values:\n{opts}\nAnswer with JSON only, in the form {ex}"


class Extractor:
    def __init__(self, adapter: bool = False, train: bool = False):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.proc.image_processor.do_image_splitting = False
        self.proc.image_processor.size = {"longest_edge": 512}
        self.proc.tokenizer.padding_side = "right" if train else "left"
        self.dtype = torch.float16 if FP16 and not train else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=self.dtype).cuda()
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(ADAPTER)).merge_and_unload()
        self.arts = load.articles()
        self.schema, self.labels, self.ok = S.build(self.arts)
        self.split = S.split(self.arts["product_code"].to_numpy())
        self.has = np.load(EMB / "has_image.npy")
        self.ids = self.arts["article_id"].to_numpy()
        self.photos = ImagePack()
        self.photos.warm()
        self.pool = ThreadPoolExecutor(8)

    def rows(self, part: int, n: int | None, seed: int = 0) -> np.ndarray:
        r = np.flatnonzero((self.split == part) & self.ok & self.has)
        return r if n is None or n >= len(r) else np.sort(np.random.default_rng(seed).choice(r, n, replace=False))

    def target(self, i: int) -> str:
        return self.schema.render({k: v[i] for k, v in self.labels.items()})

    def batch(self, idx, prompt: str, targets: list[str] | None = None):
        def read(i):
            im = self.photos.open(self.ids[i])
            sq = Image.new("RGB", (512, 512), (255, 255, 255))
            sq.paste(im, ((512 - im.width) // 2, (512 - im.height) // 2))
            return [sq]

        images = list(self.pool.map(read, idx))
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        head = self.proc.apply_chat_template(msg, add_generation_prompt=True)
        text = [head + (" " + t + "<end_of_utterance>" if targets else "") for t in (targets or [""] * len(images))]
        x = self.proc(text=text, images=images, return_tensors="pt", padding=True)
        return {k: v.cuda().to(self.dtype) if v.is_floating_point() else v.cuda() for k, v in x.items()}

    @torch.inference_mode()
    def generate(self, idx, prompt: str, grammar: Grammar | None, max_new: int = 48) -> list[str]:
        x = self.batch(idx, prompt)
        n = x["input_ids"].shape[1]
        kw = {}
        if grammar:
            kw["prefix_allowed_tokens_fn"] = lambda _b, ids: grammar.allowed(ids[n:].tolist())
        eos = self.proc.tokenizer.convert_tokens_to_ids("<end_of_utterance>")
        out = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, eos_token_id=eos, **kw)
        return self.proc.batch_decode(out[:, n:], skip_special_tokens=True)

    def generate_fast(self, idx, prompt: str, grammar: Grammar) -> list[str]:
        """Same answers as `generate` with a grammar, with fewer model steps."""
        return self.proc.batch_decode(decode(self.model, self.batch(idx, prompt), grammar), skip_special_tokens=True)

    def grammar(self) -> Grammar:
        t = self.proc.tokenizer
        g = Grammar(t, self.schema, t.convert_tokens_to_ids("<end_of_utterance>"))
        # The assistant turn starts with a space before the opening brace
        first = t(' {"color":', add_special_tokens=False)["input_ids"]
        g.stages[0] = Grammar._trie([first])
        return g


def train(n: int, batch: int, lr: float, epochs: int) -> None:
    from peft import LoraConfig, get_peft_model

    ex = Extractor(train=True)
    rows = ex.rows(0, n)
    model = ex.model
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|up_proj|down_proj|gate_proj)|.*connector.*proj"))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(rows)} photos, {sum(p.numel() for p in params) / 1e6:.2f}M trainable", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * (len(rows) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=FP16)
    rng = np.random.default_rng(0)
    tok = ex.proc.tokenizer
    marker = tok("Assistant:", add_special_tokens=False)["input_ids"]
    t0, run, step, log = time.time(), [], 0, []
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(rows)
        for i in range(0, len(perm) - batch + 1, batch):
            idx = perm[i:i + batch]
            x = ex.batch(idx, SHORT, [ex.target(j) for j in idx])
            y = x["input_ids"].clone()
            for b in range(len(y)):  # learn only the answer, not the prompt
                ids = y[b].tolist()
                start = max(j for j in range(len(ids) - len(marker)) if ids[j:j + len(marker)] == marker) + len(marker)
                y[b, :start] = -100
            y[x["attention_mask"] == 0] = -100
            with torch.autocast("cuda", dtype=torch.float16, enabled=FP16):
                loss = model(**x, labels=y).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            run.append(loss.item())
            step += 1
            if step % 100 == 0 or step == steps:
                log.append({"step": step, "loss": float(np.mean(run)), "s": time.time() - t0})
                print(f"{step}/{steps}", log[-1], f"mem {torch.cuda.max_memory_allocated() / 1e9:.2f}GB", flush=True)
                run = []
            if step % 500 == 0:
                model.save_pretrained(str(ADAPTER))
    model.save_pretrained(str(ADAPTER))
    (ADAPTER / "train_log.json").write_text(json.dumps({"n": len(rows), "lr": lr, "epochs": epochs, "log": log}))


def run(ex: Extractor, rows, prompt: str, grammar, batch: int, part=None) -> tuple[list[str], float]:
    """Returns answers and seconds per photo. With `part`, finished batches are kept and an interrupted run resumes."""
    done = [json.loads(x) for x in part.read_text().splitlines()] if part and part.exists() else []
    assert [r for d in done for r in d["rows"]] == list(rows[:sum(len(d["rows"]) for d in done)])
    first = sum(len(d["rows"]) for d in done)
    for i in range(first, len(rows), batch):
        t0 = time.time()
        idx = rows[i:i + batch]
        text = ex.generate(idx, prompt, grammar)
        done.append({"rows": [int(j) for j in idx], "text": text, "s": time.time() - t0})
        if part:
            with open(part, "a") as f:
                f.write(json.dumps(done[-1]) + "\n")
        if (i // batch) % 25 == 24:
            print(f"{i + len(idx)}/{len(rows)}", flush=True)
    return [t for d in done for t in d["text"]], sum(d["s"] for d in done) / len(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bench", "train", "eval", "extract"])
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--adapter", action="store_true")
    p.add_argument("--rows", help=".npy file of article indices to extract")
    a = p.parse_args()
    S.OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        train(a.n, a.batch, a.lr, a.epochs)
        return
    ex = Extractor(adapter=a.adapter)
    prompt = SHORT if a.adapter else long_prompt(ex.schema)
    if a.cmd == "bench":
        r = ex.rows(1, 32)
        for g in (None, ex.grammar()):
            out, s = run(ex, r, prompt, g, a.batch)
            print("constrained" if g else "free", f"{s * 1e3:.0f} ms/photo", out[:3])
        t0 = time.time()
        fast = [t for i in range(0, len(r), a.batch) for t in ex.generate_fast(r[i:i + a.batch], prompt, g)]
        sec = (time.time() - t0) / len(r)
        same = np.mean([x.strip() == y.strip() for x, y in zip(fast, out, strict=True)])
        print("fast", f"{sec * 1e3:.0f} ms/photo, {same:.1%} the same as constrained")
        return
    name = "tuned" if a.adapter else "zeroshot"
    if a.cmd == "eval":
        rows = ex.rows(2, a.n)
        parts = [S.OUT / f"{name}_{a.n}_{k}.part.jsonl" for k in ("free", "schema")]
        free, _ = run(ex, rows, prompt, None, a.batch, parts[0])
        cons, sec = run(ex, rows, prompt, ex.grammar(), a.batch, parts[1])
        (S.OUT / f"{name}.json").write_text(json.dumps(
            {"rows": rows.tolist(), "free": free, "constrained": cons, "seconds_per_photo": sec}))
        for f in parts:
            f.unlink()
        print(name, "invalid without schema:", np.mean([ex.schema.parse(t) is None for t in free]))
        return
    rows = np.load(a.rows) if a.rows else np.flatnonzero(ex.has)
    part = S.OUT / "extracted.jsonl"
    done = {json.loads(x)["a"] for x in part.read_text().splitlines()} if part.exists() else set()
    rows = np.array([r for r in rows if r not in done])
    g = ex.grammar()
    t0 = time.time()
    with open(part, "a") as f:
        for i in range(0, len(rows), a.batch):
            idx = rows[i:i + a.batch]
            for j, t in zip(idx, ex.generate_fast(idx, prompt, g), strict=True):
                f.write(json.dumps({"a": int(j), "text": t.strip()}) + "\n")
            f.flush()
            if (i // a.batch) % 100 == 99:
                print(f"extracted {i + len(idx)}/{len(rows)} {(i + len(idx)) / (time.time() - t0):.1f}/s", flush=True)


if __name__ == "__main__":
    main()

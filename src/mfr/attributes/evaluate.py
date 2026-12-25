"""Score the extractor against zero-shot and CLIP baselines, and build the disagreement review sheet.

Usage: python -m mfr.attributes.evaluate
"""
import json

import numpy as np
import polars as pl
import torch
from sklearn.metrics import accuracy_score, f1_score

from mfr.attributes import schema as S
from mfr.config import EMB, ROOT, save_result
from mfr.data import load
from mfr.embeddings.encode import MODEL as CLIP
from mfr.embeddings.encode import _features


def linear_probe(x, y, xt, classes: int, epochs: int = 30) -> np.ndarray:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x, y, xt = (torch.from_numpy(v).to(dev) for v in (x.astype(np.float32), y, xt.astype(np.float32)))
    m = torch.nn.Linear(x.shape[1], classes).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(x) // 1024 + 1))
    for _ in range(epochs):
        for i in torch.randperm(len(x), device=dev).split(1024):
            loss = torch.nn.functional.cross_entropy(m(x[i] * 10), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.inference_mode():
        return m(xt * 10).argmax(1).cpu().numpy()


@torch.inference_mode()
def clip_zero_shot(image: np.ndarray, values: dict[str, list[str]]) -> dict[str, np.ndarray]:
    from transformers import CLIPModel, CLIPTokenizerFast

    m, t = CLIPModel.from_pretrained(CLIP).eval(), CLIPTokenizerFast.from_pretrained(CLIP)
    form = {"color": "a photo of a {} garment", "pattern": "a garment with a {} pattern", "garment_type": "a photo of a {}"}
    out = {}
    for f, v in values.items():
        e = _features(m.get_text_features(**t([form[f].format(x.lower()) for x in v], padding=True, return_tensors="pt")))
        e = torch.nn.functional.normalize(e, dim=1).numpy()
        out[f] = (image.astype(np.float32) @ e.T).argmax(1)
    return out


def scores(y: np.ndarray, p: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    f1 = lambda a, b: f1_score(a, b, average="macro", labels=np.unique(y), zero_division=0)  # noqa: E731
    boots = []
    for _ in range(200):
        i = rng.integers(0, len(y), len(y))
        boots.append((accuracy_score(y[i], p[i]), f1(y[i], p[i])))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"accuracy": {"mean": accuracy_score(y, p), "lo": lo[0], "hi": hi[0]},
            "macro_f1": {"mean": f1(y, p), "lo": lo[1], "hi": hi[1]}}


def main() -> None:
    arts = load.articles()
    sc, labels, ok = S.build(arts)
    split = S.split(arts["product_code"].to_numpy())
    has = np.load(EMB / "has_image.npy")
    image = np.load(EMB / "image.npy")
    runs = {n: json.loads((S.OUT / f"{n}.json").read_text()) for n in ("zeroshot", "tuned")}
    rows = np.array(runs["tuned"]["rows"])
    assert runs["zeroshot"]["rows"] == runs["tuned"]["rows"]
    code = {f: {v: i for i, v in enumerate(vs)} for f, vs in sc.values.items()}
    y = {f: np.array([code[f][v] for v in labels[f]]) for f in sc.values}
    train = np.flatnonzero((split == 0) & ok & has)
    zs = clip_zero_shot(image[rows], sc.values)
    out = {"test_photos": len(rows), "labels": {f: len(v) for f, v in sc.values.items()}, "models": {}}
    preds = {}
    for n, r in runs.items():
        parsed = [sc.parse(t) for t in r["constrained"]]
        preds[n] = {f: np.array([code[f][p[f]] if p else -1 for p in parsed]) for f in sc.values}
        out["models"][n] = {"invalid_rate_free": float(np.mean([sc.parse(t) is None for t in r["free"]])),
                            "invalid_rate_with_schema": float(np.mean([p is None for p in parsed])),
                            "seconds_per_photo": r["seconds_per_photo"]}
    preds["clip_zeroshot"] = zs
    preds["clip_linear_probe"] = {f: linear_probe(image[train], y[f][train], image[rows], len(sc.values[f])) for f in y}
    for n, p in preds.items():
        rec = out["models"].setdefault(n, {})
        rec["fields"] = {f: scores(y[f][rows], p[f]) for f in y}
        rec["mean_macro_f1"] = float(np.mean([v["macro_f1"]["mean"] for v in rec["fields"].values()]))
        rec["mean_accuracy"] = float(np.mean([v["accuracy"]["mean"] for v in rec["fields"].values()]))
    print(save_result("attributes", out).read_text())

    sheet = S.OUT / "review_200.csv"
    if sheet.exists() and (pl.read_csv(sheet, infer_schema=False)["verdict"].fill_null("") != "").any():
        print(f"{sheet.name} already has verdicts in it, so it was left alone")
        return
    # 200 disagreements for a person to judge: is the model wrong, or is the catalogue label wrong?
    dis = [(i, f) for f in y for i in np.flatnonzero(preds["tuned"][f] != y[f][rows])]
    pick = np.random.default_rng(0).permutation(len(dis))[:200]
    pl.DataFrame([{"article_id": int(arts["article_id"][int(rows[dis[k][0]])]), "field": dis[k][1],
                   "catalogue": sc.values[dis[k][1]][y[dis[k][1]][rows[dis[k][0]]]],
                   "model": sc.values[dis[k][1]][preds["tuned"][dis[k][1]][dis[k][0]]],
                   "verdict": "", "note": ""} for k in pick]).write_csv(sheet)
    print(f"{len(dis)} disagreements; review sheet: {sheet.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

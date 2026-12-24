"""Encode product photos and text with FashionCLIP (MIT licence).

Writes L2-normalised float16 matrices aligned with the article index.

Usage: python -m mfr.embeddings.encode [--limit N] [--skip-text]
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from mfr.config import EMB, FP16
from mfr.data import load
from mfr.data.images import ImagePack

MODEL = "patrickjohncyh/fashion-clip"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def item_text(r: dict) -> str:
    return (f"{r['prod_name']}. {r['colour_group_name']} {r['graphical_appearance_name']} "
            f"{r['product_type_name']}, {r['index_group_name']}. {r['detail_desc']}")


def to_square(img: Image.Image, size: int = 224) -> np.ndarray:
    """Pad to square instead of centre-cropping: product photos are tall."""
    img = img.copy()
    img.thumbnail((size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return np.asarray(canvas, np.uint8)


def _load(args) -> np.ndarray | None:
    pack, article_id = args
    try:
        return to_square(pack.open(article_id))
    except (OSError, SyntaxError) as e:
        print(f"unreadable photo {article_id}: {e}")
        return None


def _features(out) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--skip-text", action="store_true", help="keep the existing text.npy")
    a = p.parse_args()
    from transformers import CLIPModel, CLIPTokenizerFast

    EMB.mkdir(parents=True, exist_ok=True)
    arts = load.articles()
    if a.limit:
        arts = arts.head(a.limit)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL, dtype=torch.float16 if FP16 and dev == "cuda" else torch.float32)
    model = model.to(dev).eval()
    norm = torch.nn.functional.normalize

    if not a.skip_text:
        tok = CLIPTokenizerFast.from_pretrained(MODEL)
        texts = [item_text(r) for r in arts.iter_rows(named=True)]
        out = np.zeros((len(texts), 512), np.float16)
        t0 = time.time()
        order = np.argsort([len(t) for t in texts])[::-1]  # similar lengths together, so little padding is computed
        for s in range(0, len(texts), 256):
            rows = order[s:s + 256]
            enc = tok([texts[i] for i in rows], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
            out[rows] = norm(_features(model.get_text_features(**enc)).float(), dim=-1).cpu().numpy()
            if s % 12800 == 0:
                print(f"text: {s}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
        np.save(EMB / "text.npy", out)
        print(f"text: {len(texts)} in {time.time() - t0:.0f}s", flush=True)

    pack = ImagePack()
    ids = arts["article_id"].to_list()
    # File order: random reads on a hard disk are hundreds of times slower
    jobs = sorted(((i, (pack, x)) for i, x in enumerate(ids) if x in pack), key=lambda j: pack.offset(j[1][1]))
    img_out = np.zeros((len(ids), 512), np.float16)
    has = np.zeros(len(ids), bool)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    t0 = time.time()
    with ThreadPoolExecutor(12) as pool:
        pending = None
        for s in range(0, len(jobs), a.batch):
            chunk = jobs[s:s + a.batch]
            nxt = jobs[s + a.batch:s + 2 * a.batch]
            futs = pending or [pool.submit(_load, j[1]) for j in chunk]
            pending = [pool.submit(_load, j[1]) for j in nxt] if nxt else None
            got = [(c[0], f.result()) for c, f in zip(chunk, futs, strict=True)]
            got = [(i, x) for i, x in got if x is not None]
            if not got:
                continue
            x = torch.from_numpy(np.stack([g[1] for g in got])).to(dev).permute(0, 3, 1, 2).float() / 255
            x = ((x - mean) / std).to(model.dtype)
            idx = [g[0] for g in got]
            img_out[idx] = norm(_features(model.get_image_features(pixel_values=x)).float(), dim=-1).cpu().numpy()
            has[idx] = True
            if (s // a.batch) % 80 == 0:
                print(f"images: {s + len(chunk)}/{len(jobs)} {(s + len(chunk)) / (time.time() - t0):.0f}/s", flush=True)
    np.save(EMB / "image.npy", img_out)
    np.save(EMB / "has_image.npy", has)
    print(f"images: {has.sum()} of {len(ids)} articles in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

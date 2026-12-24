"""Pick the products to extract attributes for, and turn the extracted JSON into product-tower inputs.

Usage:
    python -m mfr.attributes.merge pick --weeks 26     # writes data/attributes/rows.npy
    python -m mfr.attributes.vlm extract --adapter --rows data/attributes/rows.npy
    python -m mfr.attributes.merge build               # writes data/emb/extracted_meta.npy
"""
import argparse
import json

import numpy as np

from mfr.attributes import schema as S
from mfr.config import EMB, NEW_ITEM_MAX_PURCHASES, TEST_START
from mfr.data import load


def pick(weeks: int, n_items: int, has_image: np.ndarray) -> np.ndarray:
    """Recent sellers plus everything still new, chosen only from what was known before the test week.

    Choosing by test-week sales would make "has an attribute" a hint that the product is about to sell.
    New products come first, so a run that is stopped early still covers them.
    """
    total = load.item_counts(TEST_START, n_items)
    recent = load.item_counts(TEST_START, n_items, TEST_START - 7 * weeks) > 0
    new = total < NEW_ITEM_MAX_PURCHASES
    return np.concatenate([np.flatnonzero(new & has_image), np.flatnonzero(recent & ~new & has_image)])


def build(lines: list[str], sc: S.Schema, n_items: int) -> tuple[np.ndarray, int]:
    """Codes per field, 0 = no attributes. Returns (codes, number of rejected rows)."""
    code = {f: {v: i + 1 for i, v in enumerate(vals)} for f, vals in sc.values.items()}
    out, bad = np.zeros((n_items, len(code)), np.int64), 0
    for line in lines:
        r = json.loads(line)
        obj = sc.parse(r["text"])
        if obj is None:
            bad += 1
            continue
        out[r["a"]] = [code[f][obj[f]] for f in code]
    return out, bad


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pick", "build"])
    p.add_argument("--weeks", type=int, default=26)
    a = p.parse_args()
    arts = load.articles()
    S.OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "pick":
        rows = pick(a.weeks, arts.height, np.load(EMB / "has_image.npy"))
        np.save(S.OUT / "rows.npy", rows)
        print(f"{len(rows)} products to extract")
        return
    meta, bad = build((S.OUT / "extracted.jsonl").read_text().splitlines(), S.build(arts)[0], arts.height)
    np.save(EMB / "extracted_meta.npy", meta)
    print(f"{(meta[:, 0] > 0).sum()} products with attributes, {bad} rejected")


if __name__ == "__main__":
    main()

"""Write a small made-up dataset in the project's encoded format, so tests and CI never need H&M's data.

Usage: python scripts/make_synthetic.py OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl


def main(out: Path, n_items: int = 600, n_cust: int = 1500, days: int = 734, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    (out / "proc").mkdir(parents=True, exist_ok=True)
    (out / "emb").mkdir(exist_ok=True)
    kind = rng.integers(0, 12, n_items)
    colour = rng.integers(0, 8, n_items)
    pl.DataFrame({
        "article_id": np.arange(n_items) + 100_000_000, "a": np.arange(n_items, dtype=np.int32),
        "product_code": np.arange(n_items) // 3, "prod_name": [f"Item {i}" for i in range(n_items)],
        "product_type_no": kind, "product_type_name": [f"Type {k}" for k in kind],
        "graphical_appearance_no": colour % 3, "graphical_appearance_name": [f"Pattern {k % 3}" for k in colour],
        "colour_group_code": colour, "colour_group_name": [f"Colour {k}" for k in colour],
        "perceived_colour_master_id": colour, "perceived_colour_master_name": [f"Colour {k}" for k in colour],
        "department_no": kind // 2, "section_no": kind // 3, "garment_group_no": kind // 4,
        "index_code": [("A", "B")[k % 2] for k in kind], "index_group_name": [("Women", "Men")[k % 2] for k in kind],
        "index_name": [("Ladieswear", "Divided", "Menswear", "Sport", "Children Sizes 92-140")[k % 5] for k in kind],
        "product_group_name": ["Garment Upper body"] * n_items,
        "detail_desc": ["A made-up product."] * n_items,
    }).write_parquet(out / "proc" / "articles.parquet")
    age = rng.integers(17, 75, n_cust).astype(float)
    pl.DataFrame({
        "customer_id": [f"c{i:05d}" for i in range(n_cust)], "c": np.arange(n_cust, dtype=np.int32),
        "age": [None if i % 50 == 0 else a for i, a in enumerate(age)],
        "club_member_status": ["ACTIVE"] * n_cust, "fashion_news_frequency": ["NONE", "Regularly"] * (n_cust // 2),
    }).write_parquet(out / "proc" / "customers.parquet")
    # Customers prefer one product type; products launch over time, and the last ones have little history
    n = 40_000
    c = rng.integers(0, n_cust, n)
    day = np.sort(rng.integers(0, days, n))
    launch = np.sort(rng.integers(-200, days, n_items))
    taste = rng.integers(0, 12, n_cust)
    item = np.zeros(n, np.int32)
    for i in range(n):
        ok = np.flatnonzero((launch <= day[i]) & (launch > day[i] - 300))
        like = ok[kind[ok] == taste[c[i]]]
        item[i] = rng.choice(like) if len(like) and rng.random() < 0.7 else rng.choice(ok)
    pl.DataFrame({"c": c.astype(np.int32), "a": item, "day": day.astype(np.int16),
                  "price": (0.01 + 0.002 * kind[item]).astype(np.float32),
                  "channel": rng.integers(1, 3, n).astype(np.int8)}).sort("c", "day", "a").write_parquet(
        out / "proc" / "transactions.parquet")
    base = {"image": rng.normal(size=(12, 512)), "text": rng.normal(size=(12, 512))}
    for k, v in base.items():
        x = v[kind] + 0.8 * rng.normal(size=(n_items, 512))
        np.save(out / "emb" / f"{k}.npy", (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16))
    np.save(out / "emb" / "has_image.npy", np.ones(n_items, bool))
    print(f"synthetic data in {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

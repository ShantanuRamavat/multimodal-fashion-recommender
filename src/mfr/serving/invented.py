"""A copy of an exported bundle in which every customer is made up, for the public demo.

Each shopper gets an age, a style and favourite kinds of product and colours, and then "buys" products that were on sale
on that day. The only inputs are product-level totals such as weekly sales, so no real customer's record is used.

Usage: python -m mfr.serving.invented --customers 500 --version demo
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from mfr.data import load
from mfr.ranking.features import CUST_COLS, ITEM_COLS
from mfr.retrieval.data import customer_groups
from mfr.serving.export import BUNDLE

STYLES = {  # name: (share of shoppers, youngest, oldest, H&M index names)
    "ladieswear": (0.45, 22, 68, ["Ladieswear", "Ladies Accessories"]),
    "young fashion": (0.2, 18, 29, ["Divided", "Ladies Accessories"]),
    "menswear": (0.2, 19, 65, ["Menswear"]),
    "sportswear": (0.08, 19, 50, ["Sport"]),
    "children's clothes": (0.07, 27, 44, ["Children Sizes 92-140", "Baby Sizes 50-98", "Children Sizes 134-170"]),
}
SKIP_GROUPS = ["Underwear", "Underwear/nightwear", "Nightwear", "Unknown"]
AGE_BINS = [20, 25, 30, 35, 45, 55, 65]  # the same edges as FeatureStore


def shopper(rng, item: dict, asof: int) -> dict:
    """One made-up person and their purchases, oldest first."""
    names = list(STYLES)
    style = names[rng.choice(len(names), p=[STYLES[n][0] for n in names])]
    _, young, old, indexes = STYLES[style]
    age = int(rng.integers(young, old + 1))
    fits = np.isin(item["index"], indexes) & ~np.isin(item["group"], SKIP_GROUPS) & (item["sales"] > 0)
    # Popularity, pulled towards products whose buyers are about this age
    w = np.where(fits, item["sales"] ** 0.7 * np.exp(-((item["buyer_age"] - age) / 12) ** 2 / 2), 0)
    kinds = rng.choice(np.unique(item["kind"][w > 0]), 40)
    totals = np.array([w[item["kind"] == k].sum() for k in kinds])
    liked_kinds = np.unique(rng.choice(kinds, 4, p=totals / totals.sum()))
    colours = np.unique(item["colour"][w > 0])
    totals = np.array([w[item["colour"] == c].sum() for c in colours])
    liked_colours = np.unique(rng.choice(colours, min(3, len(colours)), replace=False, p=totals / totals.sum()))
    w = w * np.where(np.isin(item["kind"], liked_kinds), 6, 1) * np.where(np.isin(item["colour"], liked_colours), 4, 1)
    trips = np.sort(asof - 1 - np.minimum(rng.exponential(110, 1 + rng.poisson(6)).astype(int), 400))
    items, days = [], []
    for day in trips:
        p = np.where((item["first"] <= day) & (day <= item["last"]), w, 0)
        if p.sum() == 0:
            continue
        for i in rng.choice(len(p), 1 + rng.poisson(1.2), p=p / p.sum()):
            items.append(i)
            days.append(day)
    price = item["price"][items] * rng.choice([1, 1, 1, 0.8], len(items))
    return {"age": age, "style": style, "colours": [str(c).lower() for c in liked_colours], "items": np.array(items, np.int32),
            "days": np.array(days, np.int16), "prices": price.astype(np.float32),
            "online": rng.random(len(items)) < rng.random(), "club": rng.random() < 0.9, "news": rng.random() < 0.35}


def tables(people: list[dict], type_no: np.ndarray, dept_no: np.ndarray, asof: int) -> dict[str, np.ndarray]:
    """The customer half of a bundle. Same definitions as features/local.py; a test compares the two."""
    cust = np.full((len(people), len(CUST_COLS)), np.nan, np.float32)
    aff = {"type": ([], []), "dept": ([], [])}
    for c, s in enumerate(people):
        d, p = s["days"].astype(int), s["prices"].astype(np.float64)
        row = {"c_age": s["age"], "c_club_active": s["club"], "c_news": s["news"], "c_cnt_all": len(d),
               "c_cnt_4w": (d >= asof - 28).sum(), "c_cnt_12w": (d >= asof - 84).sum(), "c_active_days": len(np.unique(d))}
        if len(d):
            row |= {"c_days_since_last": asof - d.max(), "c_price": p.mean(), "c_online_share": np.mean(s["online"])}
        if len(d) > 1:
            row["c_price_sd"] = p.std(ddof=1)
        for k, v in row.items():
            cust[c, CUST_COLS.index(k)] = v
        recent = s["items"][d >= asof - 182]
        for name, col in (("type", type_no), ("dept", dept_no)):
            k, n = np.unique(col[recent], return_counts=True)
            aff[name][0].append(c * 100_000 + k.astype(np.int64))
            aff[name][1].append((n / max(n.sum(), 1)).astype(np.float32))
    n = np.array([len(s["items"]) for s in people])
    age = cust[:, 0]
    import polars as pl

    out = {"customer_id": np.arange(len(people)), "cust": cust, "age_bin": np.digitize(np.nan_to_num(age, nan=32), AGE_BINS),
           "age_group": customer_groups(pl.DataFrame({"age": age.astype(np.float64)})),
           "lo": np.cumsum(n) - n, "hi": np.cumsum(n)}
    out |= {f"h_{k}": np.concatenate([s[k] for s in people]) for k in ("items", "days", "prices")}
    for name, (k, v) in aff.items():
        out[f"aff_{name}_key"], out[f"aff_{name}_val"] = np.concatenate(k), np.concatenate(v)
    return out


def main(customers: int, version: str, source: str | None = None, seed: int = 0) -> Path:
    src, out = BUNDLE / (source or (BUNDLE / "CURRENT").read_text().strip()), BUNDLE / version
    if out.resolve() == src.resolve():
        raise SystemExit("choose a version name other than the source bundle")
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("customers.npz", "meta.json"):
            shutil.copyfile(f, out / f.name)
    meta = json.loads((src / "meta.json").read_text())
    z, arts, asof = np.load(src / "items.npz"), load.articles(), meta["asof"]
    col = {n: z["item"][:, i] for i, n in enumerate(ITEM_COLS)}
    item = {"sales": np.nan_to_num(col["i_cnt_all"]), "buyer_age": np.nan_to_num(col["i_buyer_age"], nan=36),
            "price": np.nan_to_num(col["i_price"], nan=float(np.nanmedian(col["i_price"]))),
            "first": asof - np.nan_to_num(col["i_days_since_first"], nan=-1), "last": asof - np.nan_to_num(col["i_days_since_last"], nan=1e4),
            "index": arts["index_name"].to_numpy(), "group": arts["product_group_name"].to_numpy(),
            "kind": arts["product_type_name"].to_numpy(), "colour": arts["perceived_colour_master_name"].to_numpy()}
    rng = np.random.default_rng(seed)
    people = [shopper(rng, item, asof) for _ in range(customers)]
    np.savez(out / "customers.npz", **tables(people, z["type"], z["dept"], asof))
    (out / "shoppers.json").write_text(json.dumps([{k: s[k] for k in ("age", "style", "colours")} for s in people]), encoding="utf8")
    (out / "meta.json").write_text(json.dumps({**meta, "version": version, "invented_customers": True}))
    n = [len(s["items"]) for s in people]
    print(f"{out}: {customers} made-up customers, {np.median(n):.0f} purchases in the middle case")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--customers", type=int, default=500)
    p.add_argument("--version", default="demo")
    p.add_argument("--source", help="bundle to copy the products and models from, default the current one")
    a = p.parse_args()
    main(a.customers, a.version, a.source)

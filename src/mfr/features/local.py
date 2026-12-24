"""The Spark job's features computed with Polars, for tests, CI and small replays.

tests/test_features.py checks both implementations against each other when Spark output is available.
"""
import polars as pl

from mfr.config import FEAT, PROC


def build(asof: int, root=None) -> None:
    out = (root or FEAT) / f"asof={asof}"
    d = asof
    tx = pl.scan_parquet(PROC / "transactions.parquet").filter(pl.col("day") < d).with_columns(pl.col("day").cast(pl.Int32))
    arts = pl.scan_parquet(PROC / "articles.parquet")
    cust = pl.scan_parquet(PROC / "customers.parquet")
    day, online = pl.col("day"), (pl.col("channel") == 2).cast(pl.Float64).mean()
    total = tx.group_by("a").agg(pl.len().alias("i_cnt_all"), day.min().alias("first"), day.max().alias("last"),
                                 pl.col("price").max().alias("i_max_price"), pl.col("c").n_unique().alias("i_buyers"))
    rec = tx.filter(day >= d - 28).join(cust.select("c", pl.col("age").cast(pl.Float64)), on="c", how="left").group_by("a").agg(
        (day >= d - 1).sum().alias("i_cnt_1d"), (day >= d - 7).sum().alias("i_cnt_1w"),
        ((day >= d - 14) & (day < d - 7)).sum().alias("i_cnt_prev_w"), pl.len().alias("i_cnt_4w"),
        pl.col("price").mean().alias("i_price"), pl.col("age").mean().alias("i_buyer_age"),
        pl.col("age").std().alias("i_buyer_age_sd"), online.alias("i_online_share"))
    item = (
        arts.select("a", "product_code").join(total, on="a", how="left").join(rec, on="a", how="left")
        .with_columns(pl.col("i_cnt_all", "i_cnt_1d", "i_cnt_1w", "i_cnt_prev_w", "i_cnt_4w", "i_buyers").fill_null(0).cast(pl.Int64))
        .with_columns(pl.col("i_cnt_1w").sum().over("product_code").alias("i_code_cnt_1w"),
                      ((pl.col("i_cnt_1w") + 1) / (pl.col("i_cnt_prev_w") + 1)).alias("i_trend"),
                      (d - pl.col("first")).alias("i_days_since_first"), (d - pl.col("last")).alias("i_days_since_last"),
                      (1 - pl.col("i_price") / pl.col("i_max_price")).alias("i_discount"),
                      (pl.col("i_cnt_all") / pl.max_horizontal(pl.col("i_buyers"), 1)).alias("i_rebuy"))
        .drop("product_code", "first", "last").sort("a")
    )
    agg = tx.group_by("c").agg(
        pl.len().alias("c_cnt_all"), (day >= d - 28).sum().alias("c_cnt_4w"), (day >= d - 84).sum().alias("c_cnt_12w"),
        (d - day.max()).alias("c_days_since_last"), pl.col("price").mean().alias("c_price"),
        pl.col("price").std().alias("c_price_sd"), online.alias("c_online_share"), day.n_unique().alias("c_active_days"))
    customer = (
        cust.select("c", pl.col("age").alias("c_age"), (pl.col("club_member_status") == "ACTIVE").cast(pl.Int32).alias("c_club_active"),
                    (pl.col("fashion_news_frequency") == "Regularly").cast(pl.Int32).alias("c_news"))
        .join(agg, on="c", how="left")
        .with_columns(pl.col("c_cnt_all", "c_cnt_4w", "c_cnt_12w", "c_active_days").fill_null(0))
    )
    tables = {"item": item, "customer": customer}
    for col, name, alias in (("product_type_no", "aff_type", "x_type_share"), ("department_no", "aff_dept", "x_dept_share")):
        tables[name] = (tx.filter(day >= d - 182).join(arts.select("a", pl.col(col).alias("k")), on="a")
                        .group_by("c", "k").agg(pl.len().alias("n"))
                        .select("c", "k", (pl.col("n") / pl.col("n").sum().over("c")).cast(pl.Float32).alias(alias)))
    for name, t in tables.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        t.collect().write_parquet(out / name / "part-0.parquet")

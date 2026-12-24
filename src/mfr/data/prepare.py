"""Encode the raw H&M tables as compact integer-indexed parquet files.

Usage: python -m mfr.data.prepare
"""
import polars as pl

from mfr.config import DAY0, PROC, RAW

EXPECTED_ROWS = 33_265_846  # total across the three tables in the RelBench copy


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    articles = (
        pl.read_parquet(RAW / "articles" / "*.parquet")
        .with_columns(pl.col("article_id").cast(pl.Int64), pl.col("product_code").cast(pl.Int64))
        .sort("article_id")
        .with_row_index("a")
        .with_columns(pl.col("a").cast(pl.Int32), pl.col("detail_desc").fill_null(""))
    )
    customers = (
        pl.read_parquet(RAW / "customers" / "*.parquet")
        .sort("customer_id")
        .with_row_index("c")
        .with_columns(pl.col("c").cast(pl.Int32))
    )
    articles.write_parquet(PROC / "articles.parquet")
    customers.write_parquet(PROC / "customers.parquet")

    cmap = customers.select("customer_id", "c").lazy()
    amap = articles.select("article_id", "a").lazy()
    parts = []
    for f in sorted((RAW / "transactions").glob("*.parquet")):
        parts.append(
            pl.scan_parquet(f)
            .with_columns(
                pl.col("article_id").cast(pl.Int64),
                (pl.col("t_dat").cast(pl.String).str.slice(0, 10).str.to_date() - pl.lit(DAY0))
                .dt.total_days().cast(pl.Int16).alias("day"),
                pl.col("price").cast(pl.Float32),
                pl.col("sales_channel_id").cast(pl.Int8).alias("channel"),
            )
            .join(cmap, on="customer_id", how="inner")
            .join(amap, on="article_id", how="inner")
            .select("c", "a", "day", "price", "channel")
            .collect()
        )
    tx = pl.concat(parts, rechunk=True).sort("c", "day", "a")
    total = tx.height + articles.height + customers.height
    assert total == EXPECTED_ROWS, f"row count {total:,} does not match RelBench {EXPECTED_ROWS:,}"
    tx.write_parquet(PROC / "transactions.parquet")
    print(f"transactions={tx.height:,} articles={articles.height:,} customers={customers.height:,} "
          f"days={tx['day'].min()}..{tx['day'].max()} rows_total={total:,}")


if __name__ == "__main__":
    main()

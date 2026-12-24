"""Spark job: customer, product and recency features as of one or more split dates.

Every feature for as-of day D uses only purchases with day < D.

Run it with scripts/run_spark.sh, or directly:
    spark-submit spark/build_features.py --data /work/data --asof 727 720 713
"""
import argparse
import time

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def item_features(tx: DataFrame, arts: DataFrame, cust: DataFrame, d: int) -> DataFrame:
    t = tx.filter(F.col("day") < d)
    recent = t.filter(F.col("day") >= d - 28).join(F.broadcast(cust.select("c", "age")), "c", "left")
    total = t.groupBy("a").agg(
        F.count("*").alias("i_cnt_all"),
        F.min("day").alias("first_day"),
        F.max("day").alias("last_day"),
        F.max("price").alias("i_max_price"),
        F.countDistinct("c").alias("i_buyers"),
    )
    rec = recent.groupBy("a").agg(
        F.sum((F.col("day") >= d - 1).cast("int")).alias("i_cnt_1d"),
        F.sum((F.col("day") >= d - 7).cast("int")).alias("i_cnt_1w"),
        F.sum(((F.col("day") >= d - 14) & (F.col("day") < d - 7)).cast("int")).alias("i_cnt_prev_w"),
        F.count("*").alias("i_cnt_4w"),
        F.avg("price").alias("i_price"),
        F.avg("age").alias("i_buyer_age"),
        F.stddev("age").alias("i_buyer_age_sd"),
        F.avg((F.col("channel") == 2).cast("double")).alias("i_online_share"),
    )
    out = arts.select("a", "product_code").join(total, "a", "left").join(rec, "a", "left")
    code = out.groupBy("product_code").agg(F.sum("i_cnt_1w").alias("i_code_cnt_1w"))
    counts = ["i_cnt_all", "i_cnt_1d", "i_cnt_1w", "i_cnt_prev_w", "i_cnt_4w", "i_code_cnt_1w", "i_buyers"]
    return (
        out.join(code, "product_code", "left")
        .fillna(0, counts)
        .withColumn("i_trend", (F.col("i_cnt_1w") + 1) / (F.col("i_cnt_prev_w") + 1))
        .withColumn("i_days_since_first", F.lit(d) - F.col("first_day"))
        .withColumn("i_days_since_last", F.lit(d) - F.col("last_day"))
        .withColumn("i_discount", 1 - F.col("i_price") / F.col("i_max_price"))
        .withColumn("i_rebuy", F.col("i_cnt_all") / F.greatest(F.col("i_buyers"), F.lit(1)))
        .drop("product_code", "first_day", "last_day")
        .orderBy("a")
    )


def customer_features(tx: DataFrame, cust: DataFrame, d: int) -> DataFrame:
    t = tx.filter(F.col("day") < d)
    agg = t.groupBy("c").agg(
        F.count("*").alias("c_cnt_all"),
        F.sum((F.col("day") >= d - 28).cast("int")).alias("c_cnt_4w"),
        F.sum((F.col("day") >= d - 84).cast("int")).alias("c_cnt_12w"),
        (F.lit(d) - F.max("day")).alias("c_days_since_last"),
        F.avg("price").alias("c_price"),
        F.stddev("price").alias("c_price_sd"),
        F.avg((F.col("channel") == 2).cast("double")).alias("c_online_share"),
        F.countDistinct("day").alias("c_active_days"),
    )
    return (
        cust.select("c", F.col("age").alias("c_age"), "club_member_status", "fashion_news_frequency")
        .withColumn("c_club_active", (F.col("club_member_status") == "ACTIVE").cast("int"))
        .withColumn("c_news", (F.col("fashion_news_frequency") == "Regularly").cast("int"))
        .drop("club_member_status", "fashion_news_frequency")
        .join(agg, "c", "left")
        .fillna(0, ["c_cnt_all", "c_cnt_4w", "c_cnt_12w", "c_active_days"])
    )


def affinity(tx: DataFrame, arts: DataFrame, d: int, col: str, name: str) -> DataFrame:
    """Share of a customer's last 26 weeks of purchases that fall in each category."""
    t = tx.filter((F.col("day") < d) & (F.col("day") >= d - 182)).join(F.broadcast(arts.select("a", col)), "a")
    g = t.groupBy("c", F.col(col).alias("k")).agg(F.count("*").alias("n"))
    tot = t.groupBy("c").agg(F.count("*").alias("tot"))
    return g.join(tot, "c").select("c", "k", (F.col("n") / F.col("tot")).cast("float").alias(name))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--asof", type=int, nargs="+", required=True)
    a = p.parse_args()
    spark = SparkSession.builder.appName("mfr-features").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    t0 = time.time()
    tx = spark.read.parquet(f"{a.data}/proc/transactions.parquet").repartition(32, "c")
    tx = tx.persist(StorageLevel.MEMORY_AND_DISK)
    arts = spark.read.parquet(f"{a.data}/proc/articles.parquet").cache()
    cust = spark.read.parquet(f"{a.data}/proc/customers.parquet").select(
        "c", "age", "club_member_status", "fashion_news_frequency").cache()
    print(f"SPARK rows={tx.count():,} load_s={time.time() - t0:.1f}", flush=True)
    for d in a.asof:
        t1 = time.time()
        out = f"{a.data}/features/asof={d}"
        item_features(tx, arts, cust, d).coalesce(1).write.mode("overwrite").parquet(f"{out}/item")
        customer_features(tx, cust, d).coalesce(4).write.mode("overwrite").parquet(f"{out}/customer")
        affinity(tx, arts, d, "product_type_no", "x_type_share").coalesce(4) \
            .write.mode("overwrite").parquet(f"{out}/aff_type")
        affinity(tx, arts, d, "department_no", "x_dept_share").coalesce(4) \
            .write.mode("overwrite").parquet(f"{out}/aff_dept")
        print(f"SPARK asof={d} s={time.time() - t1:.1f}", flush=True)
    print(f"SPARK total_s={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

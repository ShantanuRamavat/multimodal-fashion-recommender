import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from mfr.config import FEAT, PROC, TEST_START
from mfr.data import load
from mfr.features import local
from mfr.ranking import features as FE


@pytest.fixture(scope="module")
def store():
    local.build(TEST_START)
    return FE.FeatureStore(TEST_START)


def brute_item(asof, a):
    t = pl.read_parquet(PROC / "transactions.parquet").filter((pl.col("a") == a) & (pl.col("day") < asof))
    return t.filter(pl.col("day") >= asof - 7).height, t.height


def test_item_counts_match_brute_force(store):
    for a in (0, 5, 300, 599):
        w1, total = brute_item(TEST_START, a)
        row = dict(zip(FE.ITEM_COLS, store.item[a], strict=True))
        assert (row["i_cnt_1w"], row["i_cnt_all"]) == (w1, total)


def test_no_future_leakage(monkeypatch, tmp_path):
    """Changing every purchase on or after the as-of day must not change a single feature."""
    local.build(700, tmp_path / "a")
    full = pl.read_parquet(PROC / "transactions.parquet")
    (tmp_path / "proc").mkdir()
    for f in ("articles", "customers"):
        pl.read_parquet(PROC / f"{f}.parquet").write_parquet(tmp_path / "proc" / f"{f}.parquet")
    full.with_columns(pl.when(pl.col("day") >= 700).then(0).otherwise(pl.col("a")).cast(pl.Int32).alias("a")).write_parquet(
        tmp_path / "proc" / "transactions.parquet")
    monkeypatch.setattr(local, "PROC", tmp_path / "proc")
    local.build(700, tmp_path / "b")
    for t in ("item", "customer", "aff_type", "aff_dept"):
        key = ["a"] if t == "item" else ["c"] if t == "customer" else ["c", "k"]
        x, y = (pl.read_parquet(tmp_path / r / "asof=700" / t / "*.parquet").sort(key) for r in "ab")
        # parallel group-bys add floats in varying order, so allow rounding noise and nothing more
        assert_frame_equal(x, y, rel_tol=1e-9, abs_tol=1e-9)
    # negative control: a one-day leak must be visible to this comparison
    local.build(701, tmp_path / "b")
    leaked = pl.read_parquet(tmp_path / "b" / "asof=701" / "item" / "*.parquet").sort("a")
    clean = pl.read_parquet(tmp_path / "a" / "asof=700" / "item" / "*.parquet").sort("a")
    assert leaked["i_cnt_all"].sum() != clean["i_cnt_all"].sum()


def test_pair_features(store):
    hist = load.history(TEST_START)
    c = int(np.argmax(hist.hi - hist.lo))
    mine = hist.items[hist.lo[c]:hist.hi[c]]
    days = hist.days[hist.lo[c]:hist.hi[c]]
    never = np.setdiff1d(np.arange(600), mine)[0]
    x = store.build(np.array([c]), np.array([[mine[0], never]]))
    col = {n: x[:, i] for i, n in enumerate(FE.BASE_COLS)}
    assert col["x_bought"].tolist() == [(mine == mine[0]).sum(), 0]
    assert col["x_days_since_bought"][0] == TEST_START - days[mine == mine[0]].max()
    assert np.isnan(col["x_days_since_bought"][1])


def test_feature_width(store):
    assert store.build(np.arange(3), np.zeros((3, 4), int)).shape == (12, len(FE.BASE_COLS))
    assert (FEAT / f"asof={TEST_START}").exists()

"""Loaders for the encoded tables. All of them take explicit day bounds to prevent leakage."""
from dataclasses import dataclass

import numpy as np
import polars as pl

from mfr.config import PROC


def articles() -> pl.DataFrame:
    return pl.read_parquet(PROC / "articles.parquet")


def customers() -> pl.DataFrame:
    return pl.read_parquet(PROC / "customers.parquet")


def transactions(start: int = 0, end: int | None = None, columns: list[str] | None = None) -> pl.DataFrame:
    """Transactions with start <= day < end."""
    q = pl.scan_parquet(PROC / "transactions.parquet").filter(pl.col("day") >= start)
    if end is not None:
        q = q.filter(pl.col("day") < end)
    if columns:
        q = q.select(columns)
    return q.collect()


@dataclass
class Truth:
    """Distinct items bought by each customer inside a label window (CSR layout)."""

    customers: np.ndarray
    offsets: np.ndarray
    items: np.ndarray


def truth(start: int, end: int) -> Truth:
    t = transactions(start, end, ["c", "a"]).unique().sort("c", "a")
    c, counts = np.unique(t["c"].to_numpy(), return_counts=True)
    return Truth(c, np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), t["a"].to_numpy())


@dataclass
class History:
    """Purchases grouped by customer in time order. Customer c owns rows lo[c]:hi[c]."""

    lo: np.ndarray
    hi: np.ndarray
    items: np.ndarray
    days: np.ndarray
    prices: np.ndarray
    cust: np.ndarray | None = None  # owner of each row, needed only by `before`

    def before(self, day: int) -> "History":
        """The same table cut to purchases with day < `day`."""
        n = np.bincount(self.cust[self.days < day], minlength=len(self.lo))
        return History(self.lo, self.lo + n, self.items, self.days, self.prices, self.cust)

    def last(self, cust: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Most recent `length` items, right-aligned. 0 is padding, so item ids are shifted by one."""
        lo, hi = self.lo[cust], self.hi[cust]
        idx = hi[:, None] - np.arange(length, 0, -1)[None, :]
        ok = idx >= lo[:, None]
        idx = np.where(ok, idx, 0)
        return np.where(ok, self.items[idx] + 1, 0), np.where(ok, self.days[idx], -1)


def history(end: int, start: int = 0) -> History:
    n = pl.scan_parquet(PROC / "customers.parquet").select(pl.len()).collect().item()
    t = transactions(start, end, ["c", "a", "day", "price"])  # file is sorted by (c, day)
    c = t["c"].to_numpy()
    off = np.concatenate([[0], np.cumsum(np.bincount(c, minlength=n))]).astype(np.int64)
    return History(off[:-1], off[1:], t["a"].to_numpy(), t["day"].to_numpy(), t["price"].to_numpy(), c)


def item_counts(end: int, n_items: int, start: int = 0) -> np.ndarray:
    return np.bincount(transactions(start, end, ["a"])["a"].to_numpy(), minlength=n_items)

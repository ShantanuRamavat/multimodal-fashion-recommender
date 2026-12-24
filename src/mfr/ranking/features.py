"""Features for (customer, candidate) pairs, all computed as of a window's first day."""
import numpy as np
import polars as pl

from mfr.config import EMB, FEAT
from mfr.data import load

ITEM_COLS = ["i_cnt_all", "i_cnt_1d", "i_cnt_1w", "i_cnt_prev_w", "i_cnt_4w", "i_code_cnt_1w", "i_price", "i_buyer_age",
             "i_buyer_age_sd", "i_online_share", "i_trend", "i_days_since_first", "i_days_since_last", "i_discount",
             "i_rebuy"]
CUST_COLS = ["c_age", "c_club_active", "c_news", "c_cnt_all", "c_cnt_4w", "c_cnt_12w", "c_days_since_last", "c_price",
             "c_price_sd", "c_online_share", "c_active_days"]
PAIR_COLS = ["x_bought", "x_days_since_bought", "x_code_bought", "x_days_since_code", "x_type_share", "x_dept_share",
             "x_price_ratio", "x_age_gap", "x_age_pop"]
SIM_COLS = ["s_image_mean", "s_image_max", "s_text_mean", "s_text_max"]
TOWER_COLS = ["s_tower", "s_tower_rank"]
SEQ_COLS = ["s_seq", "s_seq_rank"]
BASE_COLS = ITEM_COLS + CUST_COLS + PAIR_COLS
FULL_COLS = BASE_COLS + SIM_COLS + TOWER_COLS + SEQ_COLS
SIM_HISTORY = 10


def _lookup(keys: np.ndarray, vals: np.ndarray, q: np.ndarray, default: float) -> np.ndarray:
    """Value for each query key in a sorted key table."""
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[pos] == q, vals[pos], default).astype(np.float32)


class FeatureStore:
    """Holds the Spark feature tables and purchase history for one as-of day."""

    def __init__(self, asof: int, similarity: bool = False, device: str | None = None):
        self.asof = asof
        arts = load.articles()
        self.n_items = arts.height
        root = FEAT / f"asof={asof}"
        item = pl.read_parquet(root / "item" / "*.parquet").sort("a")
        cust = pl.read_parquet(root / "customer" / "*.parquet").sort("c")
        assert item.height == self.n_items
        self.item = item.select(pl.col(ITEM_COLS).cast(pl.Float32)).to_numpy()
        self.cust = cust.select(pl.col(CUST_COLS).cast(pl.Float32)).to_numpy()
        self.type = arts["product_type_no"].to_numpy().astype(np.int64)
        self.dept = arts["department_no"].to_numpy().astype(np.int64)
        _, self.code = np.unique(arts["product_code"].to_numpy(), return_inverse=True)
        self.code = self.code.astype(np.int64)
        self.aff = {}
        for name, col in (("type", "x_type_share"), ("dept", "x_dept_share")):
            t = pl.read_parquet(root / f"aff_{name}" / "*.parquet")
            key = t["c"].to_numpy().astype(np.int64) * 100_000 + t["k"].to_numpy()
            o = np.argsort(key)
            self.aff[name] = (key[o], t[col].to_numpy()[o])
        self.hist = load.history(asof)
        # best sellers by age decade over the last week
        t = load.transactions(asof - 7, asof, ["c", "a"])
        self.age_bin = np.digitize(np.nan_to_num(self.cust[:, 0], nan=32), [20, 25, 30, 35, 45, 55, 65])
        pop = np.zeros((8, self.n_items), np.float32)
        np.add.at(pop, (self.age_bin[t["c"].to_numpy()], t["a"].to_numpy()), 1)
        self.age_pop = pop / np.maximum(pop.sum(1, keepdims=True), 1) * 1e4
        self.sim = None
        if similarity:
            import torch

            self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.sim = {k: torch.from_numpy(np.load(EMB / f"{k}.npy")).to(self.dev) for k in ("image", "text")}

    def _pairs(self, cust: np.ndarray, items: np.ndarray, by_code: bool) -> tuple[np.ndarray, np.ndarray]:
        """How often each candidate (or its product family) was bought before, and days since the last time."""
        lo, hi = self.hist.lo[cust], self.hist.hi[cust]
        n = hi - lo
        rows = np.repeat(np.arange(len(cust)), n)
        idx = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        ids = self.hist.items[idx].astype(np.int64)
        query = items.astype(np.int64)
        if by_code:
            ids, query = self.code[ids], self.code[query]
        key = rows.astype(np.int64) * (self.n_items + 1) + ids
        q = (np.arange(len(cust), dtype=np.int64)[:, None] * (self.n_items + 1) + query).ravel()
        if not len(key):
            return np.zeros(len(q), np.float32), np.full(len(q), np.nan, np.float32)
        o = np.argsort(key, kind="stable")  # stable: the last row of each key is the latest purchase
        k, first, cnt = np.unique(key[o], return_index=True, return_counts=True)
        day = self.hist.days[idx][o][first + cnt - 1]
        return _lookup(k, cnt, q, 0), self.asof - _lookup(k, day, q, np.nan)

    def _similarity(self, cust: np.ndarray, items: np.ndarray) -> list[np.ndarray]:
        h, _ = self.hist.last(cust, SIM_HISTORY)
        if isinstance(self.sim["image"], np.ndarray):
            return self._similarity_numpy(h, items)
        import torch

        h = torch.from_numpy(h.astype(np.int64)).to(self.dev)
        it = torch.from_numpy(items.astype(np.int64)).to(self.dev)
        mask = h > 0
        out = []
        for name in ("image", "text"):
            e = self.sim[name]
            s = torch.einsum("bkd,bld->bkl", e[it].float(), e[(h - 1).clamp(min=0)].float())
            mean = (s * mask[:, None]).sum(2) / mask.sum(1).clamp(min=1)[:, None]
            mx = s.masked_fill(~mask[:, None], -1).amax(2)
            empty = ~mask.any(1)
            mean[empty], mx[empty] = float("nan"), float("nan")
            out += [mean.cpu().numpy().ravel(), mx.cpu().numpy().ravel()]
        return out

    def _similarity_numpy(self, h: np.ndarray, items: np.ndarray) -> list[np.ndarray]:
        """Same result without PyTorch, for the API container."""
        out = []
        for name in ("image", "text"):
            e = self.sim[name]
            mean = np.full(items.shape, np.nan, np.float32)
            mx = np.full(items.shape, np.nan, np.float32)
            for r in range(len(items)):
                past = h[r][h[r] > 0] - 1
                if len(past):
                    s = e[items[r]].astype(np.float32) @ e[past].astype(np.float32).T
                    mean[r], mx[r] = s.mean(1), s.max(1)
            out += [mean.ravel(), mx.ravel()]
        return out

    def build(self, cust: np.ndarray, items: np.ndarray, tower: np.ndarray | None = None,
              seq: np.ndarray | None = None) -> np.ndarray:
        """Feature matrix [len(cust) * K, F]. Columns follow BASE_COLS, then whichever deep signals are given."""
        n, k = items.shape
        flat = items.ravel()
        rep = np.repeat(cust, k)
        fi, fc = self.item[flat], self.cust[rep]
        bought, since = self._pairs(cust, items, False)
        cbought, csince = self._pairs(cust, items, True)
        aff_t = _lookup(*self.aff["type"], rep.astype(np.int64) * 100_000 + self.type[flat], 0)
        aff_d = _lookup(*self.aff["dept"], rep.astype(np.int64) * 100_000 + self.dept[flat], 0)
        price_ratio = fi[:, ITEM_COLS.index("i_price")] / fc[:, CUST_COLS.index("c_price")]
        age_gap = fc[:, 0] - fi[:, ITEM_COLS.index("i_buyer_age")]
        cols = [fi, fc, np.stack([bought, since, cbought, csince, aff_t, aff_d, price_ratio, age_gap,
                                  self.age_pop[self.age_bin[rep], flat]], 1)]
        if self.sim is not None:
            cols.append(np.stack(self._similarity(cust, items), 1))
        for s in (tower, seq):
            if s is not None:
                rank = np.argsort(np.argsort(-s, axis=1), axis=1)
                cols.append(np.stack([s.ravel(), rank.ravel()], 1))
        return np.concatenate(cols, 1).astype(np.float32)

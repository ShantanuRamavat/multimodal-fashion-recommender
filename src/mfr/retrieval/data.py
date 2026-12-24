"""Training examples and item inputs for the two-tower model."""
from dataclasses import dataclass

import numpy as np

from mfr.config import EMB, NEW_ITEM_MAX_PURCHASES, date_of
from mfr.data import load

META = ["product_type_no", "graphical_appearance_no", "colour_group_code", "perceived_colour_master_id",
        "department_no", "section_no", "garment_group_no", "index_code"]
AGE_EDGES = np.array([20, 25, 30, 35, 45, 55, 65])


def item_meta(arts) -> tuple[np.ndarray, list[int]]:
    cols, sizes = [], []
    for m in META:
        _, codes = np.unique(arts[m].to_numpy(), return_inverse=True)
        cols.append(codes + 1)
        sizes.append(int(codes.max()) + 2)
    return np.stack(cols, 1).astype(np.int64), sizes


def customer_groups(cust) -> np.ndarray:
    """Age group, 0 = unknown."""
    age = cust["age"].cast(float).to_numpy()
    return np.where(np.isnan(age), 0, np.digitize(np.nan_to_num(age), AGE_EDGES) + 1).astype(np.int64)


def item_state(asof: int, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Time-varying item inputs as of a day, plus a mask of items treated as new.

    New items get an "unknown popularity" input rather than zero sales, so they are not buried for being new.
    """
    t = load.transactions(asof - 28, asof, ["a", "day"])
    a, d = t["a"].to_numpy(), t["day"].to_numpy()
    w1 = np.bincount(a[d >= asof - 7], minlength=n_items)
    w4 = np.bincount(a, minlength=n_items)
    total = load.item_counts(asof, n_items)
    new = total < NEW_ITEM_MAX_PURCHASES
    feats = np.stack([np.log1p(w1) / 5, np.log1p(w4) / 6, np.log1p(total) / 8], 1).astype(np.float32)
    feats[new] = 0
    return feats, new


@dataclass
class Week:
    start: int
    cust: np.ndarray  # one row per distinct (customer, item) bought that week
    item: np.ndarray
    state: np.ndarray
    new: np.ndarray
    freq: np.ndarray  # probability that an in-batch negative is this item


def week(start: int, n_items: int) -> Week:
    t = load.transactions(start, start + 7, ["c", "a"]).unique()
    c, a = t["c"].to_numpy(), t["a"].to_numpy()
    state, new = item_state(start, n_items)
    return Week(start, c, a, state, new, np.bincount(a, minlength=n_items) / len(a))


def season(day: int) -> int:
    return date_of(day).month - 1


def load_embeddings(arts) -> dict[str, np.ndarray]:
    return {"image": np.load(EMB / "image.npy"), "text": np.load(EMB / "text.npy")}

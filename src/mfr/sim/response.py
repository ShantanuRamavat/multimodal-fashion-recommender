"""Shopper response model used by every simulation.

A logistic model of P(buy | customer, item seen) fitted on purchases from an older week, with a position effect on top.
It only sees plain features (affinity, price, popularity, earlier purchases) and never the recommender's own scores.

What is assumed rather than learned, because H&M's data has no impressions:
  * the chance of looking at slot r is 1 / log2(r + 1);
  * the overall purchase rate is calibrated to BASE_RATE per viewed item.
Every result built on this is a simulation, not evidence about real traffic.
"""
from dataclasses import dataclass

import numpy as np

from mfr.ranking import features as FE

BASE_RATE = 0.01
COLS = ["i_cnt_1w", "i_cnt_4w", "i_trend", "i_days_since_first", "i_discount", "x_bought", "x_code_bought",
        "x_type_share", "x_dept_share", "x_price_ratio", "x_age_gap", "x_age_pop"]


def examine(k: int) -> np.ndarray:
    return 1 / np.log2(np.arange(2, k + 2))


def design(raw: np.ndarray) -> np.ndarray:
    x = np.stack([raw[:, FE.BASE_COLS.index(c)] for c in COLS], 1).astype(np.float64)
    for c in ("i_cnt_1w", "i_cnt_4w", "i_days_since_first", "x_bought", "x_code_bought", "x_age_pop", "i_trend"):
        j = COLS.index(c)
        x[:, j] = np.log1p(np.maximum(x[:, j], 0))
    j = COLS.index("x_price_ratio")
    x[:, j] = np.abs(np.log(np.clip(x[:, j], 0.05, 20)))
    j = COLS.index("x_age_gap")
    x[:, j] = np.abs(x[:, j]) / 10
    return np.nan_to_num(x)


@dataclass
class Response:
    mean: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float

    def utility(self, raw: np.ndarray) -> np.ndarray:
        return (design(raw) - self.mean) / self.sd @ self.coef + self.intercept

    def p_view(self, raw: np.ndarray, shape: tuple[int, int], item_effect: np.ndarray | None = None) -> np.ndarray:
        """Purchase probability given the shopper looks at the item."""
        u = self.utility(raw).reshape(shape)
        if item_effect is not None:
            u = u + item_effect
        return 1 / (1 + np.exp(-u))


def fit(seed: int = 0, n_customers: int = 15000, variant: str = "baseline") -> Response:
    """Fit on the week before the validation week, using the baseline's candidates.

    Which candidates are used matters: the model only learns to tell purchases from *those* alternatives.
    ab.py repeats the experiment with variant="tower_gbm" (two-tower candidates) to show how much.
    """
    from sklearn.linear_model import LogisticRegression

    from mfr.ranking.gbm import Window

    w = Window("rank_train", variant)
    rows = np.random.default_rng(seed).choice(len(w.cust), n_customers, replace=False)
    X, y, _ = w.training_set(rows, 40, seed)
    x = design(X)
    mean, sd = x.mean(0), x.std(0) + 1e-9
    m = LogisticRegression(max_iter=500).fit((x - mean) / sd, y)
    r = Response(mean, sd, m.coef_[0], 0.0)
    # Negatives were subsampled, so set the intercept from the target base rate over random catalog-wide exposures.
    u = np.sort(r.utility(X[y == 0]))
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(u + mid)))).mean() < BASE_RATE else (lo, mid)
    r.intercept = (lo + hi) / 2
    return r

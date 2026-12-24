"""Exploration for new products, and off-policy evaluation from logged propensities.

Pure ranking never learns about products it does not show. Here two of twelve slots can go to new products, chosen by
Thompson sampling, and the long-run result is compared with pure ranking.

New products get a hidden quality the ranker cannot see. Both policies fold observed sales back into their scores
every simulated day, so the only difference is what they choose to show.

Usage: python -m mfr.sim.bandit
"""
import numpy as np

from mfr.config import NEW_ITEM_MAX_PURCHASES, TEST_START, save_result
from mfr.data import load
from mfr.eval.frozen import bootstrap_ci
from mfr.ranking.features import FeatureStore
from mfr.ranking.gbm import CAND
from mfr.sim import response as R

SLOTS = 12
QUALITY = (0.0, 0.4, -0.5)  # mean hidden appeal: average, main setting, worse than average
EXPLORE_POS = (5, 9)  # mid-list, so the strongest slots stay with the ranker


class World:
    """Shoppers, their 50 ranked candidates, and a pool of new products relevant to each of them."""

    def __init__(self, n_customers: int, n_new: int = 400, pool: int = 30, seed: int = 0):
        rng = np.random.default_rng(seed)
        resp = R.fit()
        fs = FeatureStore(TEST_START)
        z = np.load(CAND / "ranked_full_test.npz")
        rows = np.sort(rng.choice(len(z["customers"]), n_customers, replace=False))
        self.cust, self.items = z["customers"][rows], z["items"][rows]
        self.rank_score = z["scores"][rows]
        self.n_items = fs.n_items
        prior = load.item_counts(TEST_START, fs.n_items)
        recent = load.item_counts(TEST_START + 7, fs.n_items, TEST_START)
        self.is_new = prior < NEW_ITEM_MAX_PURCHASES
        launched = np.flatnonzero(self.is_new & (recent > 0))
        new = rng.choice(launched, min(n_new, len(launched)), replace=False)
        self.noise = np.zeros(fs.n_items)
        self.noise[new] = rng.normal(0, 1.0, len(new))
        self.launched = np.zeros(fs.n_items, bool)
        self.launched[new] = True
        self.pool = np.stack([rng.choice(new, pool, replace=False) for _ in rows])
        f = lambda it: resp.p_view(fs.build(self.cust, it), it.shape)  # noqa: E731
        self.base_rank, self.p_prior = f(self.items), f(self.pool)  # what the ranker believes
        self.set_quality(QUALITY[1])

    def set_quality(self, mean: float) -> None:
        """Hidden appeal of new products, on the log-odds scale. An assumption, so main() also varies it."""
        q = np.where(self.launched, self.noise + mean, 0)
        shift = lambda p, it: 1 / (1 + (1 - p) / p * np.exp(-q[it]))  # noqa: E731
        self.p_rank, self.p_new = shift(self.base_rank, self.items), shift(self.p_prior, self.pool)


def thompson_probs(a: np.ndarray, b: np.ndarray, rng, draws: int = 200) -> np.ndarray:
    """Probability that each pool item is chosen, by Monte Carlo, mixed with 5% uniform so none is zero."""
    s = rng.beta(a[..., None], b[..., None], (*a.shape, draws))
    win = np.eye(a.shape[-1])[s.argmax(-2)].mean(-2)
    return 0.95 * win + 0.05 / a.shape[-1]


def simulate(w: World, explore: bool, days: int, per_day: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ex = R.examine(SLOTS)
    # Beta posterior on purchase rate per examined view for every item. The prior is weak and pessimistic.
    a, b = np.full(w.n_items, 0.5), np.full(w.n_items, 60.0)
    sales, daily, shown, new_views, logs = 0, [], set(), 0, []
    for _ in range(days):
        rows = rng.choice(len(w.cust), per_day, replace=False)
        items, p = w.items[rows, :SLOTS].copy(), w.p_rank[rows, :SLOTS].copy()
        pool, pp = w.pool[rows], w.p_new[rows]
        # Both policies promote a new product once observed sales prove it beats the weakest ranked slot.
        post = a[pool] / (a[pool] + b[pool])
        seen = a[pool] + b[pool] > 120
        best = np.where(seen, post, 0).argmax(1)
        r = np.arange(per_day)
        proven = np.where(seen, post, 0)[r, best] > R.BASE_RATE * 1.5
        items[proven, -1], p[proven, -1] = pool[r, best][proven], pp[r, best][proven]
        if explore:
            taken = np.zeros_like(pool, bool)
            taken[r[proven], best[proven]] = True
            for pos in EXPLORE_POS:
                prob = thompson_probs(a[pool], b[pool], rng)
                prob = np.where(taken, 0, prob)
                prob /= prob.sum(1, keepdims=True)
                j = (prob.cumsum(1) > rng.random((per_day, 1))).argmax(1)
                items[:, pos], p[:, pos] = pool[r, j], pp[r, j]
                logs.append((rows, j, prob[r, j], pos))
                taken[r, j] = True
        buy = rng.random(p.shape) < p * ex
        sales += buy.sum()
        daily.append(buy.sum(1).mean())
        shown.update(items.ravel().tolist())
        new_views += w.is_new[items].sum()
        np.add.at(a, items, buy)
        np.add.at(b, items, ex * np.ones_like(p) - buy)
        if explore:
            for k, pos in enumerate(EXPLORE_POS):
                rec = logs[-len(EXPLORE_POS) + k]
                logs[-len(EXPLORE_POS) + k] = (*rec, buy[:, pos])
    return {"sales_per_1k": 1000 * sales / (days * per_day), "daily": np.array(daily) * 1000,
            "coverage": len(shown) / w.n_items, "new_view_share": new_views / (days * per_day * SLOTS), "logs": logs}


def off_policy(w: World, seed: int = 0, n: int = 40000) -> dict:
    """Estimate a new exploration policy from another policy's logs, then check against the simulator's truth."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(w.cust), n)
    m = w.pool.shape[1]
    exam = R.examine(SLOTS)[EXPLORE_POS[0]]
    logit = lambda p, t: np.exp(np.log(p) * t) / np.exp(np.log(p) * t).sum(1, keepdims=True)  # noqa: E731
    noise = np.exp(np.random.default_rng(1).normal(0, 0.5, w.p_prior.shape))
    behaviour = 0.8 * logit(w.p_prior, 0.5)[rows] + 0.2 / m
    target = logit(w.p_prior * noise, 1.5)[rows]
    j = (behaviour.cumsum(1) > rng.random((n, 1))).argmax(1)
    r = np.arange(n)
    y = (rng.random(n) < w.p_new[rows][r, j] * exam).astype(float)
    weight = target[r, j] / behaviour[r, j]
    model = w.p_prior[rows] * exam
    dr = (target * model).sum(1) + weight * (y - model[r, j])
    truth = float((target * w.p_new[rows] * exam).sum(1).mean())
    snips = float((weight * y).sum() / weight.sum())
    boots = []
    for _ in range(500):
        i = rng.integers(0, n, n)
        boots.append((weight[i] * y[i]).sum() / weight[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"true_value": truth, "naive_log_average": float(y.mean()), "ips": bootstrap_ci(weight * y),
            "snips": {"mean": snips, "lo": float(lo), "hi": float(hi)}, "doubly_robust": bootstrap_ci(dr),
            "effective_sample_size": float(weight.sum() ** 2 / (weight**2).sum()), "n": n}


def main(days: int = 60, per_day: int = 1500, runs: int = 8) -> None:
    w = World(12000)
    res = {k: [simulate(w, k == "bandit", days, per_day, s) for s in range(runs)] for k in ("ranking", "bandit")}
    out = {"simulated": True, "days": days, "customers_per_day": per_day, "runs": runs, "policies": {}}
    for k, rs in res.items():
        out["policies"][k] = {m: bootstrap_ci(np.array([r[m] for r in rs])) for m in
                              ("sales_per_1k", "coverage", "new_view_share")}
        d = np.mean([r["daily"] for r in rs], 0)
        out["policies"][k]["first_10_days"] = float(d[:10].mean())
        out["policies"][k]["last_10_days"] = float(d[-10:].mean())
        out["policies"][k]["daily"] = d.round(2).tolist()
    diff = np.array([b["sales_per_1k"] / a["sales_per_1k"] - 1 for a, b in
                     zip(res["ranking"], res["bandit"], strict=True)])
    out["bandit_lift"] = bootstrap_ci(diff)
    out["off_policy"] = off_policy(w)
    # Exploration only pays if some new products are good. How much does the answer depend on that assumption?
    out["sensitivity"] = {}
    for q in (QUALITY[0], QUALITY[2]):
        w.set_quality(q)
        d = [simulate(w, True, days, per_day, s)["sales_per_1k"] / simulate(w, False, days, per_day, s)["sales_per_1k"] - 1
             for s in range(runs // 2)]
        out["sensitivity"][str(q)] = bootstrap_ci(np.array(d))
    print(save_result("bandit", out).read_text()[:3000])


if __name__ == "__main__":
    main()

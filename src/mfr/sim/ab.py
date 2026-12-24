"""Simulated A/B test: LightGBM baseline (control) against the full system (treatment).

Usage: python -m mfr.sim.ab
"""
import hashlib
import math

import numpy as np

from mfr.config import TEST_START, WINDOWS, save_result
from mfr.data import load
from mfr.eval import frozen
from mfr.ranking.features import FeatureStore
from mfr.ranking.gbm import CAND
from mfr.sim import response as R

ARMS = {"control": "baseline", "treatment": "full"}


def assign(customer_ids, salt: str, share: float = 0.5) -> np.ndarray:
    """Stable assignment: the same customer and salt always land in the same arm. True = treatment."""
    h = [int.from_bytes(hashlib.blake2b(f"{salt}:{c}".encode(), digest_size=8).digest(), "big") for c in customer_ids]
    return np.array(h, dtype=np.float64) / 2**64 < share


def sample_size(p: float, rel_mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Customers per arm to detect a relative change in a conversion rate."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    q = p * (1 + rel_mde)
    return math.ceil(z**2 * (p * (1 - p) + q * (1 - q)) / (q - p) ** 2)


def lift_ci(control: np.ndarray, treat: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference in means (normal interval) and relative lift (delta method)."""
    mc, mt = control.mean(), treat.mean()
    vc, vt = control.var(ddof=1) / len(control), treat.var(ddof=1) / len(treat)
    d, se = mt - mc, math.sqrt(vc + vt)
    rel_se = math.sqrt(vt / mc**2 + mt**2 * vc / mc**4)
    return {"control": float(mc), "treatment": float(mt), "diff": {"mean": d, "lo": d - 1.96 * se, "hi": d + 1.96 * se},
            "lift": {"mean": mt / mc - 1, "lo": mt / mc - 1 - 1.96 * rel_se, "hi": mt / mc - 1 + 1.96 * rel_se},
            "z": d / se, "n_control": len(control), "n_treatment": len(treat)}


def conversion(resp: R.Response, fs: FeatureStore, sessions: int) -> tuple[np.ndarray, dict]:
    """Chance that each customer buys from each arm's 12 items within a week."""
    lists = {}
    for arm, tag in ARMS.items():
        z = np.load(CAND / f"ranked_{tag}_test.npz")
        cust, items = z["customers"], z["items"][:, :12]
        p = np.concatenate([resp.p_view(fs.build(cust[s:s + 5000], items[s:s + 5000]), items[s:s + 5000].shape)
                            for s in range(0, len(cust), 5000)])
        lists[arm] = 1 - np.prod((1 - p * R.examine(12)) ** sessions, axis=1)
    return cust, lists


def diagnose(fs: FeatureStore, sessions: int) -> dict:
    """Why simulation and offline metrics can disagree: real purchases, list popularity, and the simulator's own bias."""
    truth, out = load.truth(*WINDOWS["test"]), {}
    hit = {}
    for arm, tag in ARMS.items():
        items = np.load(CAND / f"ranked_{tag}_test.npz")["items"][:, :12]
        hit[arm] = frozen.hits(items, truth).any(1).astype(float)
        out[arm] = {"bought_something_from_list_in_real_data": float(hit[arm].mean()),
                    "median_sales_last_week_of_listed_items": float(np.median(fs.item[items, 2]))}
    out["real_hit_rate_difference"] = frozen.paired_diff_ci(hit["treatment"], hit["control"])
    _, lists = conversion(R.fit(variant="tower_gbm"), fs, sessions)
    out["true_lift_if_shoppers_fitted_on_two_tower_candidates"] = float(
        lists["treatment"].mean() / lists["control"].mean() - 1)
    return out


def main(sessions: int = 3, mde: float = 0.05) -> None:
    fs = FeatureStore(TEST_START)
    resp = R.fit()
    cust, lists = conversion(resp, fs, sessions)
    truth = lists["treatment"].mean() / lists["control"].mean() - 1
    need = sample_size(float(lists["control"].mean()), mde)
    treat = assign(cust, "mfr-exp-1")
    rng = np.random.default_rng(0)
    outcome = rng.random(len(cust)) < np.where(treat, lists["treatment"], lists["control"])
    main_test = lift_ci(outcome[~treat].astype(float), outcome[treat].astype(float))
    # A/A test and interval coverage: does the procedure behave when repeated?
    aa, cover = [], []
    for _ in range(300):
        a = rng.random(len(cust)) < 0.5
        y0 = (rng.random(len(cust)) < lists["control"]).astype(float)
        aa.append(abs(lift_ci(y0[~a], y0[a])["z"]) > 1.96)
        y1 = (rng.random(len(cust)) < np.where(a, lists["treatment"], lists["control"])).astype(float)
        r = lift_ci(y1[~a], y1[a])["lift"]
        cover.append(r["lo"] <= truth <= r["hi"])
    out = {"simulated": True, "assumptions": {"base_rate": R.BASE_RATE, "sessions_per_week": sessions,
                                              "examination": "1/log2(rank+1)"},
           "response_coefficients": dict(zip(R.COLS, resp.coef.round(3).tolist(), strict=True)),
           "design": {"relative_mde": mde, "power": 0.8, "alpha": 0.05, "needed_per_arm": need,
                      "available_per_arm": int(min(treat.sum(), (~treat).sum()))},
           "result": main_test, "true_lift_in_simulator": float(truth),
           "diagnosis": diagnose(fs, sessions),
           "checks": {"aa_false_positive_rate": float(np.mean(aa)), "interval_coverage": float(np.mean(cover))}}
    print(save_result("ab_test", out).read_text())


if __name__ == "__main__":
    main()

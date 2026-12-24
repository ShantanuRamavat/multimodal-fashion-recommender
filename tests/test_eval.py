import numpy as np
import pytest

from mfr.data.load import Truth
from mfr.eval import frozen

# Changing the evaluation code invalidates every published number. Do not update this hash casually.
FROZEN_SHA256 = "9b2a7d235a761fed36c363bb8fece1c1d55e0b466b20b456b182e5be3c3d61f8"


def make_truth(rows):
    return Truth(np.arange(len(rows)), np.cumsum([0] + [len(r) for r in rows]).astype(np.int64),
                 np.concatenate([np.sort(r) for r in rows]).astype(np.int64))


def brute(pred, true, k=12):
    ap, dcg, n = 0.0, 0.0, 0
    for i, p in enumerate(pred[:k]):
        if p in true:
            n += 1
            ap += n / (i + 1)
            dcg += 1 / np.log2(i + 2)
    m = min(len(true), k)
    return ap / m, dcg / sum(1 / np.log2(i + 2) for i in range(m))


def test_code_is_frozen():
    assert frozen.code_hash() == FROZEN_SHA256


def test_matches_brute_force():
    rng = np.random.default_rng(1)
    rows = [rng.choice(60, rng.integers(1, 20), replace=False) for _ in range(200)]
    preds = np.stack([rng.permutation(60)[:20] for _ in rows])
    preds[::7, 9:] = -1
    v = frozen.ranking_values(preds, make_truth(rows))
    want = np.array([brute(p, set(r.tolist())) for p, r in zip(preds, rows, strict=True)])
    np.testing.assert_allclose(v["map12"], want[:, 0])
    np.testing.assert_allclose(v["ndcg12"], want[:, 1])


def test_perfect_and_empty():
    t = make_truth([np.array([3, 5]), np.array([1])])
    perfect = np.full((2, 12), -1)
    perfect[0, :2], perfect[1, 0] = [5, 3], 1
    assert frozen.ranking_values(perfect, t)["map12"].tolist() == [1, 1]
    assert frozen.ranking_values(np.full((2, 12), -1), t)["ndcg12"].tolist() == [0, 0]


def test_new_item_recall_only_counts_new_items():
    t = make_truth([np.array([0, 1]), np.array([0])])
    prior = np.array([100, 2])
    r = frozen.retrieval_report(np.array([[1, 7], [0, 7]]), t, prior, ks=(2,))
    assert r["recall2"]["mean"] == pytest.approx(0.75)
    assert r["new_item_recall2"] == {"mean": 1.0, "lo": 1.0, "hi": 1.0, "n": 1}


def test_bootstrap_interval_covers_mean():
    v = np.random.default_rng(0).normal(1, 1, 5000)
    ci = frozen.bootstrap_ci(v)
    assert ci["lo"] < ci["mean"] < ci["hi"]
    assert ci["hi"] - ci["lo"] == pytest.approx(2 * 1.96 / np.sqrt(5000), rel=0.15)

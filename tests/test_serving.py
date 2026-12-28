import os
import sys
import time
from pathlib import Path

import fakeredis
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def bundle():
    import make_synthetic_bundle

    return make_synthetic_bundle.main(Path(os.environ["MFR_DATA"]))


@pytest.fixture
def engine(bundle):
    from mfr.serving.engine import Engine

    return Engine(bundle, fakeredis.FakeRedis(), rerank_budget_ms=2000, rerank=True)


def test_full_path_and_cache(engine):
    a, b = engine.recommend(3), engine.recommend(3)
    assert a.source == b.source == "reranker", a.error
    assert a.items == b.items and len(set(a.items)) == 12
    assert (a.cache_hit, b.cache_hit) == (False, True)


def test_online_matches_offline(engine, bundle):
    """The exported ONNX path must produce the same candidates and scores as the training code."""
    from mfr.config import TEST_START
    from mfr.ranking.features import FeatureStore
    from mfr.ranking.gbm import CAND

    src = np.load(bundle / "customers.npz")["source_index"]
    z = np.load(CAND / "hybrid_test.npz")
    seq = np.load(CAND / "hybrid_test_seq.npy")
    fs = FeatureStore(TEST_START, similarity=True, device="cpu")
    for c in range(5):
        row = int(np.flatnonzero(z["customers"] == src[c])[0])
        v, _ = engine.user_vector(c)
        items, tower = engine.retrieve(c, v)
        np.testing.assert_allclose(np.sort(tower), np.sort(z["scores"][row]), atol=2e-3)
        own = engine.store.hist.last(np.array([c]), 30)[0][0]
        assert set(own[own > 0] - 1) <= set(items.tolist())
        off = fs.build(src[[c]], z["items"][[row]], z["scores"][[row]], seq[[row]])
        on = engine.store.build(np.array([c]), z["items"][[row]], z["scores"][[row]], seq[[row]])
        np.testing.assert_allclose(on, off, rtol=1e-3, atol=1e-3, equal_nan=True)


def test_slow_reranker_falls_back_to_ranker(engine):
    engine.batcher.fn = lambda x: time.sleep(0.5)
    engine.budget = 0.02
    t0 = time.time()
    r = engine.recommend(1)
    assert r.source == "ranker" and len(r.items) == 12
    assert time.time() - t0 < 0.4


def test_broken_reranker_falls_back_to_ranker(engine):
    def boom(x):
        raise RuntimeError("gpu gone")

    engine.batcher.fn = boom
    r = engine.recommend(1)
    assert r.source == "ranker" and "gpu gone" in r.error


def test_reranker_switched_off_is_not_a_fallback(engine):
    engine.use_reranker = False
    r = engine.recommend(1)
    assert r.source == "ranker" and r.error is None and "rerank" not in r.timings_ms


def test_total_failure_returns_popular(engine):
    engine.retrieve = None
    r = engine.recommend(1)
    assert r.source == "popular" and len(r.items) == 12
    assert engine.recommend(10**9).source == "popular"


def test_redis_outage_is_not_fatal(engine):
    from mfr.serving.engine import BoundedCache

    class Down:
        def get(self, *a, **k):
            raise ConnectionError

        set = get

    engine.cache = BoundedCache(Down())
    assert engine.recommend(2).source == "reranker"


def test_hanging_redis_does_not_hold_up_requests(engine):
    """A lost host can block on its name for seconds. Only the first few requests may wait, and only briefly."""
    from mfr.serving.engine import BoundedCache

    calls = []

    class Hangs:
        def get(self, *a, **k):
            calls.append(1)
            time.sleep(1.5)

        set = get

    engine.cache = BoundedCache(Hangs())
    for c in range(6):
        t0 = time.perf_counter()
        engine.user_vector(c)
        assert time.perf_counter() - t0 < 0.5
    before = len(calls)
    engine.user_vector(7)
    assert engine.cache.skip_until > time.monotonic() and len(calls) == before  # skipped by now


def test_one_slow_cache_call_does_not_switch_the_cache_off(engine):
    get, slow = engine.cache.client.get, [True]

    def slow_once(key):
        if slow.pop() if slow else False:
            time.sleep(0.2)
        return get(key)

    engine.cache.client.get = slow_once
    assert [engine.recommend(5).cache_hit for _ in range(2)] == [False, True]


def test_invented_customers(bundle):
    """Same feature definitions as the real ones, nothing copied from a real customer, and shown only when made up."""
    from fastapi.testclient import TestClient

    from mfr.serving import invented
    from mfr.serving.app import create_app
    from mfr.serving.engine import Engine

    z, i = dict(np.load(bundle / "customers.npz")), dict(np.load(bundle / "items.npz"))
    people = [{"age": c[0], "club": c[1], "news": c[2], "online": c[9], "items": z["h_items"][a:b], "days": z["h_days"][a:b],
               "prices": z["h_prices"][a:b]} for c, a, b in zip(z["cust"], z["lo"], z["hi"], strict=True)]
    asof = Engine(bundle).store.asof
    for k, v in invented.tables(people, i["type"], i["dept"], asof).items():
        np.testing.assert_allclose(v, z[k], rtol=1e-3, atol=1e-5, equal_nan=True, err_msg=k)

    made = Engine(invented.main(20, "made-up", bundle.name))
    assert "source_index" not in np.load(bundle.parent / "made-up" / "customers.npz").files
    with TestClient(create_app(made)) as c:
        assert len(c.get("/shopper/3").json()["recent"]) and len(c.get("/recommend/3").json()["items"]) == 12
        assert c.get("/shopper/20").status_code == 404
    with TestClient(create_app(Engine(bundle))) as c:
        assert c.get("/shopper/3").status_code == 404


def test_batch_must_come_from_the_same_bundle(engine, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from mfr.serving.app import create_app

    f = tmp_path / "batch.npz"
    monkeypatch.setenv("MFR_BATCH", str(f))
    for version, status in ((engine.meta["version"], 200), ("another", 404)):
        np.savez(f, items=np.arange(1200).reshape(100, 12) % 600, created="now", bundle=version)
        with TestClient(create_app(engine)) as c:
            assert c.get("/batch/3").status_code == status


def test_http_api(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("MFR_BATCH", str(tmp_path / "none.npz"))
    from fastapi.testclient import TestClient

    from mfr.serving.app import create_app

    with TestClient(create_app(engine)) as c:
        r = c.get("/recommend/3").json()
        assert r["source"] == "reranker" and len(r["items"]) == 12
        assert c.get("/readyz").json()["customers"] == 100
        assert c.get("/recommend/3?k=0").status_code == 422
        assert "mfr_request_latency_ms_bucket" in c.get("/metrics").text
        assert c.get("/batch/3").status_code == 404
        assert "Fashion recommender" in c.get("/").text

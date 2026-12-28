"""FastAPI service.

    GET  /recommend/{customer}?k=12     real-time recommendations
    GET  /batch/{customer}              last nightly batch result, if one was loaded
    GET  /shopper/{customer}            a made-up customer's profile, for the demo
    GET  /healthz, /readyz, /metrics

Environment: MFR_BUNDLE (bundle root), REDIS_URL, KAFKA_BOOTSTRAP, RERANK_BUDGET_MS, ORT_THREADS,
RERANK (1 or 0, overrides the choice stored in the bundle)
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from mfr.serving.engine import Engine

log = logging.getLogger("mfr")
BUCKETS = (1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 250, 500, 1000)
LATENCY = Histogram("mfr_request_latency_ms", "End-to-end latency", buckets=BUCKETS)
STAGE = Histogram("mfr_stage_latency_ms", "Latency per stage", ["stage"], buckets=BUCKETS)
SOURCE = Counter("mfr_responses_total", "Responses by the stage that produced them", ["source"])
FALLBACK = Counter("mfr_fallbacks_total", "Responses served by an earlier stage because a later one failed")
CACHE = Counter("mfr_user_cache_total", "Customer embedding cache", ["result"])
COVERAGE = Gauge("mfr_catalog_coverage", "Share of the catalog shown since start")
NEW_SHARE = Gauge("mfr_new_item_share", "Share of shown items with under five earlier purchases")
DRIFT = Gauge("mfr_popularity_psi", "PSI of shown-item popularity against the reference at start-up")


class Health:
    """Coverage and drift, updated per response."""

    def __init__(self, engine: Engine, window: int = 5000):
        self.shown = np.zeros(engine.store.n_items, bool)
        pop = np.nan_to_num(engine.store.item[:, 0])
        self.decile = np.digitize(pop, np.quantile(pop, np.linspace(0.1, 0.9, 9)))
        self.is_new = engine.store.is_new
        self.window, self.recent, self.reference = window, [], None
        self.n = self.new = 0

    def update(self, items: list[int]) -> None:
        self.shown[items] = True
        self.n += len(items)
        self.new += int(self.is_new[items].sum())
        self.recent.extend(self.decile[items].tolist())
        COVERAGE.set(self.shown.mean())
        NEW_SHARE.set(self.new / self.n)
        if len(self.recent) >= self.window:
            h = np.bincount(self.recent, minlength=10) + 1.0
            h /= h.sum()
            if self.reference is None:
                self.reference = h
            DRIFT.set(float(((h - self.reference) * np.log(h / self.reference)).sum()))
            self.recent = []


def redis_client(url: str | None):
    if not url:
        return None
    import redis

    return redis.Redis.from_url(url, socket_timeout=0.02, socket_connect_timeout=0.2)


def producer(bootstrap: str | None):
    if not bootstrap:
        return None
    from confluent_kafka import Producer

    return Producer({"bootstrap.servers": bootstrap, "linger.ms": 20, "queue.buffering.max.messages": 200000})


def load_batch(path: Path, version: str) -> dict | None:
    """Rows and items are positions in one bundle, so a batch made from another bundle would show the wrong products."""
    if not path.exists():
        return None
    batch = dict(np.load(path))
    if str(batch.get("bundle")) != version:
        log.warning("batch results ignored: made from bundle %s, serving %s", batch.get("bundle"), version)
        return None
    return batch


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def life(app: FastAPI):
        if engine is not None:
            app.state.engine = engine
        else:
            root = Path(os.environ.get("MFR_BUNDLE", "data/bundle"))
            if (root / "CURRENT").exists():
                root = root / (root / "CURRENT").read_text().strip()
            app.state.engine = Engine(root, redis_client(os.environ.get("REDIS_URL")),
                                      float(os.environ.get("RERANK_BUDGET_MS", 60)), int(os.environ.get("ORT_THREADS", 2)),
                                      rerank={"1": True, "0": False}.get(os.environ.get("RERANK", "")))
        app.state.health = Health(app.state.engine)
        app.state.kafka = producer(os.environ.get("KAFKA_BOOTSTRAP"))
        batch = Path(os.environ.get("MFR_BATCH", "data/batch/recommendations.npz"))
        app.state.batch = load_batch(batch, app.state.engine.meta["version"])
        yield

    app = FastAPI(title="Multimodal fashion recommender", lifespan=life)

    @app.get("/recommend/{customer}")
    async def recommend(customer: int, request: Request, k: int = Query(12, ge=1, le=50)):
        st = request.app.state
        t0 = time.perf_counter()
        r = await run_in_threadpool(st.engine.recommend, customer, k)
        ms = (time.perf_counter() - t0) * 1e3
        LATENCY.observe(ms)
        for name, v in r.timings_ms.items():
            STAGE.labels(name).observe(v)
        SOURCE.labels(r.source).inc()
        CACHE.labels("hit" if r.cache_hit else "miss").inc()
        st.health.update(r.items)
        if r.error:
            FALLBACK.inc()
            log.warning("fallback to %s for customer %s: %s", r.source, customer, r.error)
        if st.kafka is not None:
            now = time.time()
            for pos, item in enumerate(r.items):
                st.kafka.produce("events", json.dumps({"ts": now, "type": "view", "customer": customer, "item": item,
                                                       "position": pos + 1, "source": r.source}).encode())
            st.kafka.poll(0)
        s = st.engine.store
        return {"customer": customer, "source": r.source, "latency_ms": round(ms, 2),
                "stages_ms": {n: round(v, 2) for n, v in r.timings_ms.items()}, "model_version": s.meta["version"],
                "items": [{"article_id": f"{int(s.article_id[i]):010d}", "name": s.display[i], "score": round(v, 4),
                           "new_product": bool(s.is_new[i])} for i, v in zip(r.items, r.scores, strict=True)]}

    @app.get("/batch/{customer}")
    async def batch(customer: int, request: Request):
        b = request.app.state.batch
        if b is None or not 0 <= customer < len(b["items"]):
            raise HTTPException(404, "no batch result for this customer")
        s = request.app.state.engine.store
        return {"customer": customer, "created": str(b["created"]),
                "items": [{"article_id": f"{int(s.article_id[i]):010d}", "name": s.display[i]} for i in b["items"][customer]]}

    @app.get("/shopper/{customer}")
    async def shopper(customer: int, request: Request):
        """Who a made-up customer is and what they bought. Never available for real customers."""
        s = request.app.state.engine.store
        if s.shoppers is None or not 0 <= customer < len(s.shoppers):
            raise HTTPException(404, "only made-up customers can be shown")
        items, days = s.hist.last(np.array([customer]), 8)
        return {**s.shoppers[customer], "purchases": int(s.hist.hi[customer] - s.hist.lo[customer]),
                "recent": [{"article_id": f"{int(s.article_id[i - 1]):010d}", "name": s.display[i - 1], "days_ago": int(s.asof - d)}
                           for i, d in zip(items[0][::-1], days[0][::-1], strict=True) if i > 0]}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request):
        return {"status": "ready", "bundle": request.app.state.engine.meta["version"],
                "customers": len(request.app.state.engine.store.customer_id),
                "invented_customers": request.app.state.engine.store.shoppers is not None}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    async def home():
        return (Path(__file__).parent / "demo.html").read_text(encoding="utf8")

    return app


app = create_app()

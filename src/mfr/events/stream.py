"""Stream simulated views, clicks and purchases through Kafka into ClickHouse and measure throughput.

Usage: python -m mfr.events.stream --sessions 60000   (needs `docker compose --profile events up`)
"""
import argparse
import json
import time

import numpy as np

from mfr.config import TEST_START, save_result
from mfr.events.analytics import QUERIES
from mfr.ranking.features import FeatureStore
from mfr.ranking.gbm import CAND
from mfr.sim import response as R
from mfr.sim.ab import assign

TOPIC = "events"


def simulate(sessions: int, seed: int = 0) -> tuple[list[dict], int]:
    """Two-arm traffic from the shopper response model. Clicks are more frequent than purchases by a fixed factor."""
    rng = np.random.default_rng(seed)
    resp, fs = R.fit(), FeatureStore(TEST_START)
    arms = {}
    for arm, tag in (("control", "baseline"), ("treatment", "full")):
        z = np.load(CAND / f"ranked_{tag}_test.npz")
        arms[arm] = z["customers"], z["items"][:, :12]
    cust = arms["control"][0]
    rows = rng.choice(len(cust), sessions)
    treat = assign(cust, "mfr-exp-1")[rows]
    items = np.where(treat[:, None], arms["treatment"][1][rows], arms["control"][1][rows])
    p = np.concatenate([resp.p_view(fs.build(cust[rows[s:s + 5000]], items[s:s + 5000]), items[s:s + 5000].shape)
                        for s in range(0, sessions, 5000)])
    look = R.examine(12)
    click = rng.random(p.shape) < np.minimum(p * 6, 1) * look
    buy = click & (rng.random(p.shape) < 1 / 6)
    events, eid = [], 0
    for i in range(sessions):
        arm = "treatment" if treat[i] else "control"
        for pos in range(12):
            kinds = ["view"] + (["click"] if click[i, pos] else []) + (["purchase"] if buy[i, pos] else [])
            for kind in kinds:
                events.append({"event_id": eid, "type": kind, "customer": int(cust[rows[i]]), "item": int(items[i, pos]),
                               "position": pos + 1, "arm": arm, "source": "simulator"})
                eid += 1
    return events, fs.n_items


def main() -> None:
    import clickhouse_connect
    from confluent_kafka import Producer

    p = argparse.ArgumentParser()
    p.add_argument("--sessions", type=int, default=60000)
    p.add_argument("--kafka", default="localhost:29092")
    p.add_argument("--clickhouse", default="localhost")
    p.add_argument("--clickhouse-port", type=int, default=18123)
    a = p.parse_args()
    ch = clickhouse_connect.get_client(host=a.clickhouse, port=a.clickhouse_port, username="mfr", password="mfr")
    ch.command("TRUNCATE TABLE events")
    ch.command("TRUNCATE TABLE events_minute")
    events, n_items = simulate(a.sessions)
    print(f"{len(events):,} events ready", flush=True)
    failed = []
    prod = Producer({"bootstrap.servers": a.kafka, "linger.ms": 50, "batch.num.messages": 50000, "compression.type": "lz4",
                     "enable.idempotence": True, "queue.buffering.max.messages": 500000})
    t0 = time.time()
    for e in events:
        e["ts"] = time.time()
        while True:
            try:
                prod.produce(TOPIC, json.dumps(e).encode(), key=str(e["customer"]).encode(),
                             callback=lambda err, _m: failed.append(err) if err else None)
                break
            except BufferError:
                prod.poll(0.05)
        prod.poll(0)
    prod.flush()
    t_prod = time.time() - t0
    n = 0
    while n < len(events) and time.time() - t0 < 180:
        n = ch.query("SELECT count() FROM events").result_rows[0][0]
        time.sleep(0.25)
    t_all = time.time() - t0
    out = {"simulated": True, "events": len(events), "stored": n, "failed": len(failed),
           "producer_events_per_s": len(events) / t_prod, "end_to_end_events_per_s": n / t_all, "queries": {}}
    for name, q in QUERIES.items():
        ms = []
        for _ in range(10):
            t = time.perf_counter()
            r = ch.query(q, parameters={"n_items": n_items})
            ms.append((time.perf_counter() - t) * 1e3)
        out["queries"][name] = {"median_ms": float(np.median(ms)), "columns": list(r.column_names),
                                "rows": [[float(x) if isinstance(x, (int, float)) else str(x) for x in row] for row in r.result_rows]}
    print(save_result("events", out).read_text())


if __name__ == "__main__":
    main()

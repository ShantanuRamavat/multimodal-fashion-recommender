"""Needs `docker compose --profile events up -d kafka clickhouse`. Skipped when they are not running."""
import json
import time

import pytest

pytest.importorskip("confluent_kafka")
clickhouse_connect = pytest.importorskip("clickhouse_connect")


@pytest.fixture(scope="module")
def ch():
    try:
        return clickhouse_connect.get_client(host="localhost", port=18123, username="mfr", password="mfr", connect_timeout=2)
    except Exception:  # noqa: BLE001
        pytest.skip("ClickHouse is not running")


def test_events_flow_and_duplicates_collapse(ch):
    from confluent_kafka import Producer

    from mfr.events.analytics import QUERIES

    if ch.query("SELECT count() FROM events WHERE source != 'test'").result_rows[0][0]:
        pytest.skip("the table holds a real run, which this test would erase")
    for t in ("events", "events_minute"):
        ch.command(f"TRUNCATE TABLE {t}")
    base = int(time.time()) * 1000
    ev = [{"event_id": base + i, "ts": time.time(), "type": kind, "customer": c, "item": i, "position": 1, "arm": arm, "source": "test"}
          for i, (kind, c, arm) in enumerate([("view", 1, "control"), ("view", 2, "treatment"), ("click", 2, "treatment"),
                                              ("purchase", 2, "treatment"), ("view", 3, "control"), ("view", 4, "treatment")])]
    p = Producer({"bootstrap.servers": "localhost:29092"})
    for e in ev + ev[:3]:  # three delivered twice
        p.produce("events", json.dumps(e).encode(), key=b"k")
    p.produce("events", b"not json", key=b"k")  # one broken message must not stop the stream
    # Same key, so same partition: once this row arrives, everything before it has been read
    p.produce("events", json.dumps({**ev[0], "event_id": base + 99, "arm": "end"}).encode(), key=b"k")
    p.flush(20)
    end = time.time() + 45
    while time.time() < end and not ch.query(
            f"SELECT count() FROM events WHERE event_id = {base + 99}").result_rows[0][0]:
        time.sleep(0.5)
    rows = {r[0]: r[1:4] for r in ch.query(QUERIES["conversion"]).result_rows if r[0] != "end"}
    assert rows == {"control": (2, 0, 0), "treatment": (2, 1, 1)}
    n_t, n_c, pt, pc, diff, *_ = ch.query(QUERIES["experiment"]).result_rows[0]
    assert (n_t, n_c, pt, pc, diff) == (2, 2, 0.5, 0.0, 0.5)
    cov = {r[0]: r[1] for r in ch.query(QUERIES["coverage"], parameters={"n_items": 10}).result_rows if r[0] != "end"}
    assert cov == {"control": 2, "treatment": 2}

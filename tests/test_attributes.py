import json

import numpy as np

from mfr.attributes import merge
from mfr.attributes.schema import Schema
from mfr.config import TEST_START
from mfr.data import load

SC = Schema({"color": ["Black", "Other"], "pattern": ["Solid", "Stripe"], "garment_type": ["Dress", "Other"]})


def test_schema_rejects_anything_outside_it():
    good = {"color": "Black", "pattern": "Stripe", "garment_type": "Dress"}
    assert SC.parse(json.dumps(good)) == good
    for bad in ("", "Black", "[]", json.dumps({**good, "color": "Blue"}), json.dumps({**good, "size": "M"}),
                json.dumps({"color": "Black"}), json.dumps({**good, "pattern": ["Stripe"]})):
        assert SC.parse(bad) is None


def test_build_codes_and_missing_rows():
    lines = [json.dumps({"a": 2, "text": json.dumps({"color": "Other", "pattern": "Solid", "garment_type": "Dress"})}),
             json.dumps({"a": 1, "text": "{broken"})]
    meta, bad = merge.build(lines, SC, 4)
    assert bad == 1 and meta.tolist() == [[0, 0, 0], [0, 0, 0], [2, 1, 1], [0, 0, 0]]


def test_pick_uses_nothing_from_the_test_week(monkeypatch):
    n = load.articles().height
    seen = []
    real = load.item_counts
    monkeypatch.setattr(load, "item_counts", lambda end, *a: seen.append(end) or real(end, *a))
    rows = merge.pick(26, n, np.ones(n, bool))
    assert seen and max(seen) <= TEST_START
    assert len(np.unique(rows)) == len(rows)
    assert set(np.flatnonzero(real(TEST_START, n) == 0)) <= set(rows.tolist())  # every never-sold product is included

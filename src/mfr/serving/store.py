"""Online feature store loaded from an exported bundle. Reuses the offline feature code, so the two can't drift."""
import json
from pathlib import Path

import numpy as np

from mfr.data.load import History
from mfr.ranking.features import FeatureStore


class OnlineStore(FeatureStore):
    def __init__(self, root: Path):  # deliberately does not call the offline constructor
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text())
        self.asof = self.meta["asof"]
        z = dict(np.load(root / "items.npz"))
        c = dict(np.load(root / "customers.npz"))
        self.n_items = len(z["item"])
        self.item, self.type, self.dept, self.code = z["item"], z["type"], z["dept"], z["code"]
        self.age_pop, self.popular = z["age_pop"], z["popular"]
        self.sim = {"image": z["image"], "text": z["text"]}
        self.unit, self.raw, self.seq_item = z["unit"], z["raw"], z["seq_item"]
        self.is_new, self.siblings = z["is_new"], z["siblings"]
        self.article_id = z["article_id"]
        self.cust, self.age_bin, self.age_group = c["cust"], c["age_bin"], c["age_group"]
        self.customer_id = c["customer_id"]
        self.index = {int(x): i for i, x in enumerate(self.customer_id)}
        self.aff = {k: (c[f"aff_{k}_key"], c[f"aff_{k}_val"]) for k in ("type", "dept")}
        self.hist = History(c["lo"], c["hi"], c["h_items"], c["h_days"], c["h_prices"])
        people = root / "shoppers.json"  # only a bundle of made-up customers has one
        self.shoppers = json.loads(people.read_text(encoding="utf8")) if people.exists() else None
        self.display = json.loads((root / "display.json").read_text(encoding="utf8"))

"""Label space and output schema for the photo attribute extractor."""
import json
from dataclasses import dataclass

import numpy as np

from mfr.config import DATA

FIELDS = {"color": "perceived_colour_master_name", "pattern": "graphical_appearance_name",
          "garment_type": "product_type_name"}
MIN_COUNT = 300  # rarer labels are grouped as "Other"
SKIP = {"Unknown", "undefined", "Undefined"}


@dataclass
class Schema:
    values: dict[str, list[str]]

    def json_schema(self) -> dict:
        return {"type": "object", "additionalProperties": False, "required": list(self.values),
                "properties": {k: {"type": "string", "enum": v} for k, v in self.values.items()}}

    def render(self, labels: dict[str, str]) -> str:
        return json.dumps({k: labels[k] for k in self.values})

    def parse(self, text: str) -> dict | None:
        """The parsed object if it is valid under the schema, otherwise None."""
        try:
            obj = json.loads(text.strip())
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict) or set(obj) != set(self.values):
            return None
        return obj if all(isinstance(obj[k], str) and obj[k] in v for k, v in self.values.items()) else None


def build(arts) -> tuple[Schema, dict[str, np.ndarray], np.ndarray]:
    """Returns (schema, labels per field, mask of articles with usable labels)."""
    labels, values, ok = {}, {}, np.ones(arts.height, bool)
    for f, col in FIELDS.items():
        x = arts[col].to_numpy().astype(object)
        names, counts = np.unique(x.astype(str), return_counts=True)
        keep = {n for n, c in zip(names, counts, strict=True) if c >= MIN_COUNT and n not in SKIP}
        ok &= ~np.isin(x.astype(str), list(SKIP))
        labels[f] = np.array([v if v in keep else "Other" for v in x], dtype=object)
        values[f] = sorted(keep | {"Other"})
    return Schema(values), labels, ok


def split(product_code: np.ndarray) -> np.ndarray:
    """0 = train, 1 = validation, 2 = test. Split by product code: colour variants never cross splits."""
    h = (product_code.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32) % np.uint64(100)
    return np.where(h < 80, 0, np.where(h < 90, 1, 2))


OUT = DATA / "attributes"

"""Paths, dates and split boundaries shared by every stage."""
import json
import os
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(os.environ.get("MFR_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("MFR_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROC = DATA / "proc"
EMB = DATA / "emb"
FEAT = DATA / "features"
MODELS = Path(os.environ.get("MFR_MODELS", DATA / "models"))
RESULTS = ROOT / "results"

# Days are counted from the first transaction date.
DAY0 = date(2018, 9, 20)
LAST_DATE = date(2020, 9, 22)


def day_of(d: date) -> int:
    return (d - DAY0).days


def date_of(day: int) -> date:
    return DAY0 + timedelta(days=int(day))


# Half-open [start, end) label windows. Features for a window only use days < start.
TEST_START, TEST_END = day_of(LAST_DATE) - 6, day_of(LAST_DATE) + 1
VAL_START, VAL_END = TEST_START - 7, TEST_START
RANK_START, RANK_END = VAL_START - 7, VAL_START  # labels used to fit rankers

WINDOWS = {
    "rank_train": (RANK_START, RANK_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}

# GTX 16-series cards run half precision 4-5x slower than single precision (measured: 18 against 92 photos/s in CLIP),
# so models here default to float32. Set MFR_FP16=1 on a GPU where half precision is fast.
FP16 = os.environ.get("MFR_FP16") == "1"

# Use only the installed libraries: transformers otherwise downloads compiled kernels from the hub at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

NEW_ITEM_MAX_PURCHASES = 5  # "new product" = fewer than 5 purchases before the window


def save_result(name: str, payload: dict) -> Path:
    """Write a measured result next to the hash of the evaluation code that produced it."""
    from mfr.eval.frozen import code_hash

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"eval_code_sha256": code_hash(), **payload}, indent=2, default=float) + "\n")
    return path

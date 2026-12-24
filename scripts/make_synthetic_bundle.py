"""Train tiny versions of every model on made-up data and export a serving bundle. Used by tests and CI.

Usage: python scripts/make_synthetic_bundle.py OUT_DIR
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out: Path) -> Path:
    os.environ["MFR_DATA"], os.environ["MFR_MODELS"] = str(out), str(out / "models")
    os.environ.setdefault("MFR_ROOT", str(out))  # results of a toy run must not overwrite the real ones
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import make_synthetic

    if not (out / "proc" / "transactions.parquet").exists():
        make_synthetic.main(out)
    import numpy as np
    import torch

    from mfr.config import MODELS, RANK_START, TEST_START, VAL_START
    from mfr.features import local
    from mfr.ranking import gbm, sequence
    from mfr.reranker import data as RD
    from mfr.reranker import student
    from mfr.retrieval import merge
    from mfr.retrieval import train as RT
    from mfr.retrieval.model import TowerConfig
    from mfr.serving import export

    for d in (RANK_START, VAL_START, TEST_START):
        local.build(d)
    MODELS.mkdir(parents=True, exist_ok=True)
    tr = RT.Trainer(TowerConfig(), RANK_START)
    tr.fit(20, 3, batch=128, extra_neg=128)
    tr.save("full_A")
    tr.save("full_B")
    for w in ("rank_train", "val", "test"):
        RT.evaluate(tr, "full", w, export=True)
    merge.main()
    seq = sequence.build(tr.dev)
    sequence.fit(seq, RANK_START, 20, 1e-3, batch=32, n_pos=256, n_neg=128)
    torch.save(seq.state_dict(), MODELS / "seq_B.pt")
    for w in ("rank_train", "val", "test"):
        sequence.export(seq, "hybrid", w)
    gbm.PARAMS.update(min_data_in_leaf=5, num_leaves=7)
    gbm.train("full", rounds=20)
    model = gbm.lgb.Booster(model_file=str(MODELS / "gbm_full.txt"))
    w = gbm.Window("rank_train", "full")
    ids, scores = w.rank(model, 50)
    np.savez(gbm.CAND / "ranked_full_rank_train.npz", customers=w.cust, items=ids, scores=scores)
    s = RD.get("rank_train")
    torch.save(student.fit(s, None, student.content(), epochs=2, batch=8).state_dict(), MODELS / "student.pt")
    sys.argv = ["export", "--customers", "100", "--version", "synthetic"]
    export.main()
    return export.BUNDLE / "synthetic"


if __name__ == "__main__":
    print(main(Path(sys.argv[1])))

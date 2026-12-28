"""Export everything the API needs into one versioned bundle, with models as ONNX.

Customers in the bundle are a random sample, re-keyed by row number so H&M's customer ids never leave the data folder.

Usage: python -m mfr.serving.export --customers 20000
"""
import argparse
import json
import shutil
import time

import numpy as np
import torch

from mfr.baselines.candidates import siblings
from mfr.baselines.simple import popular
from mfr.config import DATA, EMB, MODELS, TEST_START, WINDOWS
from mfr.data import load
from mfr.ranking import sequence
from mfr.ranking.features import FeatureStore
from mfr.reranker.student import Student
from mfr.retrieval import data as D
from mfr.retrieval.model import TowerConfig
from mfr.retrieval.train import Trainer

BUNDLE = DATA / "bundle"


class UserNet(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, hist_vec, hist_mask, gap, age, month):
        return self.m.user(hist_vec, hist_mask, gap, age, month)


class SeqNet(torch.nn.Module):
    """Sequence transformer with item vectors as input, so the item tables stay in the store."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        L = m.max_len
        self.register_buffer("causal", torch.ones(L, L, dtype=torch.bool).triu(1))

    def forward(self, vec, pad, gap):
        x = vec + self.m.pos.weight + self.m.gap(gap)
        return self.m.norm(self.m.enc(x, mask=self.causal, src_key_padding_mask=pad))[:, -1]


def onnx(module, args, path, names, outputs=("out",)) -> None:
    torch.onnx.export(module.eval().cpu(), args, str(path), input_names=list(names), output_names=list(outputs),
                      dynamic_axes={n: {0: "batch"} for n in (*names, *outputs)}, opset_version=17, dynamo=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--customers", type=int, default=20000)
    p.add_argument("--tower", default="full")
    p.add_argument("--version", default=time.strftime("%Y%m%d%H%M"))
    p.add_argument("--no-current", action="store_true", help="do not make this the bundle the API loads")
    a = p.parse_args()
    out = BUNDLE / a.version
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)

    arts = load.articles()
    fs = FeatureStore(TEST_START)
    tr = Trainer(TowerConfig(), TEST_START)
    tr.restore(f"{a.tower}_B")
    raw, unit = tr.item_matrix(TEST_START)
    seq = sequence.build(tr.dev)
    seq.load_state_dict(torch.load(MODELS / "seq_B.pt", weights_only=True, map_location="cpu"))
    seq.eval()
    with torch.inference_mode():
        seq_item = torch.cat([seq.item(i) for i in torch.arange(fs.n_items, device=tr.dev).split(8192)]).cpu().numpy()
    image, text = np.load(EMB / "image.npy"), np.load(EMB / "text.npy")
    _, new = D.item_state(TEST_START, fs.n_items)
    np.savez(out / "items.npz", item=fs.item, type=fs.type, dept=fs.dept, code=fs.code, age_pop=fs.age_pop,
             popular=popular(TEST_START, 500), image=image, text=text, unit=unit.cpu().numpy(), raw=raw.cpu().numpy(),
             seq_item=seq_item, is_new=new, siblings=siblings(TEST_START, fs.n_items, fs.code), article_id=arts["article_id"].to_numpy())
    (out / "display.json").write_text(json.dumps(
        [f"{r[0]} ({r[1]} {r[2]})" for r in arts.select("prod_name", "colour_group_name", "product_type_name").iter_rows()]),
        encoding="utf8")

    truth = load.truth(*WINDOWS["test"])
    cust = np.sort(np.random.default_rng(0).choice(truth.customers, min(a.customers, len(truth.customers)), replace=False))
    lo, hi = fs.hist.lo[cust], fs.hist.hi[cust]
    n = hi - lo
    idx = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    ends = np.cumsum(n)
    aff = {}
    for k, (key, val) in fs.aff.items():
        c, rest = np.divmod(key, 100_000)
        pos = np.minimum(np.searchsorted(cust, c), len(cust) - 1)
        keep = cust[pos] == c
        aff[f"aff_{k}_key"], aff[f"aff_{k}_val"] = pos[keep] * 100_000 + rest[keep], val[keep]
    np.savez(out / "customers.npz", customer_id=np.arange(len(cust)), cust=fs.cust[cust], age_bin=fs.age_bin[cust],
             age_group=tr.age[cust], lo=ends - n, hi=ends, h_items=fs.hist.items[idx], h_days=fs.hist.days[idx],
             h_prices=fs.hist.prices[idx], source_index=cust, **aff)

    L, dim, b = tr.cfg.hist_len, tr.cfg.dim, 2
    onnx(UserNet(tr.model), (torch.randn(b, L, dim), torch.ones(b, L, dtype=torch.bool), torch.ones(b, L, dtype=torch.long),
                             torch.ones(b, dtype=torch.long), torch.ones(b, dtype=torch.long)),
         out / "user_tower.onnx", ("hist_vec", "hist_mask", "gap", "age", "month"))
    onnx(SeqNet(seq), (torch.randn(b, seq.max_len, seq.dim), torch.zeros(b, seq.max_len, dtype=torch.bool),
                       torch.ones(b, seq.max_len, dtype=torch.long)), out / "sequence.onnx", ("vec", "pad", "gap"))
    # The student of the later round, whose teacher had to read the products, when there is one
    student = "student_hidden" if (MODELS / "student_hidden.pt").exists() else "student"
    st = Student(1024)
    st.load_state_dict(torch.load(MODELS / f"{student}.pt", weights_only=True, map_location="cpu"))
    onnx(st, (torch.randn(b, 20, 1024), torch.zeros(b, 20, dtype=torch.bool), torch.ones(b, 20, dtype=torch.long),
              torch.randn(b, 50, 1024), torch.randn(b, 50)), out / "student.onnx",
         ("hist", "hist_pad", "gap", "cand", "ranker_z"))
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(out / "student.onnx"), str(out / "student.int8.onnx"), weight_type=QuantType.QInt8)
    shutil.copyfile(MODELS / "gbm_full.txt", out / "gbm.txt")  # byte copy: LightGBM finds trees by byte offset
    cmp_file = DATA.parent / "results" / "reranker_comparison.json"
    cmp = json.loads(cmp_file.read_text()) if cmp_file.exists() else None
    weight = cmp["versions"][student]["blend_weight"] if cmp else 0.5
    # Serve the reranker only if it beat the ranker's own order with 95% confidence
    earned = cmp is None or cmp["all_test_customers"][f"{student} - none"]["map12"]["lo"] > 0
    (out / "meta.json").write_text(json.dumps({"version": a.version, "asof": TEST_START, "hist_len": L,
                                               "seq_len": seq.max_len, "dim": dim, "seq_dim": seq.dim,
                                               "month": D.season(TEST_START), "blend_weight": weight, "rerank": earned}))
    if not a.no_current:
        (BUNDLE / "CURRENT").write_text(a.version)
    print(f"bundle {a.version}: {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

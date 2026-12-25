import json

import numpy as np
import torch

from mfr.attributes import merge
from mfr.attributes.grammar import Grammar, decode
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


def test_fast_decoding_matches_generate():
    from transformers import LlamaConfig, LlamaForCausalLM

    eos = 1
    g = Grammar.__new__(Grammar)
    values = [[[5, 6, 7], [5, 6, 8, 9, 10], [11, 12]], [[13, 14, 15, 16], [17]], [[5, 7], [5, 8], [6]]]
    g.eos, g.stages = eos, []
    for i, v in enumerate(values):
        g.stages += [Grammar._trie([[20 + i, 30, 31]]), Grammar._trie(v)]
    g.stages.append({eos: {}})

    prompts = torch.randint(40, 64, (32, 9), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(prompts)
    for b in range(32):
        mask[b, :b % 4] = 0  # prompts of different lengths, padded on the left
    seen = set()
    for seed in range(4):
        torch.manual_seed(seed)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                             num_attention_heads=4, bos_token_id=0, eos_token_id=eos, pad_token_id=eos)).eval()
        x = {"input_ids": prompts, "attention_mask": mask}
        slow = model.generate(**x, max_new_tokens=40, do_sample=False,
                              prefix_allowed_tokens_fn=lambda _b, ids: g.allowed(ids[9:].tolist()))
        want = [r[:r.index(eos) + 1] for r in slow[:, 9:].tolist()]
        assert decode(model, x, g) == want
        seen |= {tuple(w) for w in want}
    assert len({len(w) for w in seen}) > 1  # rows really did finish at different speeds

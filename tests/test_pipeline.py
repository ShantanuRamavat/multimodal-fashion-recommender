import numpy as np
import pytest

from mfr.attributes.grammar import Grammar
from mfr.attributes.schema import Schema, split
from mfr.pipeline.gate import decide
from mfr.pipeline.registry import Registry
from mfr.sim.ab import assign, lift_ci, sample_size


def seg(a, b, c):
    return {"overall": np.array(a, float), "new_customers": np.array(b, float), "new_products": np.array(c, float)}


def test_gate_promotes_a_clear_win():
    rng = np.random.default_rng(0)
    old = rng.random(500)
    assert decide(seg(old + 0.1, old, old), seg(old, old, old)).promote


def test_gate_blocks_noise_and_segment_losses():
    rng = np.random.default_rng(0)
    old = rng.random(500)
    noise = decide(seg(old + rng.normal(0, 1, 500) * 0.2 - 0.02, old, old), seg(old, old, old))
    assert not noise.promote and "overall" in noise.reasons[0]
    loss = decide(seg(old + 0.1, old, old * 0.8), seg(old, old, old))
    assert not loss.promote and "new_products" in loss.reasons[0]


def test_registry_promote_and_rollback(tmp_path):
    f = tmp_path / "m.bin"
    r = Registry(tmp_path / "reg")
    for v in ("v1", "v2"):
        f.write_text(v)
        r.register(v, {"m.bin": f}, {"x": 1.0})
        r.promote(v)
    assert r.champion() == "v2"
    assert r.rollback("bad latency") == "v1"
    assert (r.path(r.champion()) / "m.bin").read_text() == "v1"
    with pytest.raises(FileExistsError):
        r.register("v1", {}, {})
    with pytest.raises(FileNotFoundError):
        r.promote("v9")


def test_assignment_is_stable_and_balanced():
    a = assign(range(20000), "exp")
    assert (a == assign(range(20000), "exp")).all()
    assert abs(a.mean() - 0.5) < 0.02
    assert abs((a == assign(range(20000), "other")).mean() - 0.5) < 0.02


def test_sample_size_matches_textbook_value():
    assert sample_size(0.10, 0.10) == pytest.approx(14751, rel=0.01)


def test_interval_covers_true_lift():
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(300):
        r = lift_ci((rng.random(4000) < 0.10).astype(float), (rng.random(4000) < 0.12).astype(float))["lift"]
        ok += r["lo"] <= 0.2 <= r["hi"]
    assert 0.91 <= ok / 300 <= 0.98


class CharTokenizer:
    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in s]}


def test_grammar_only_allows_schema_values():
    sc = Schema({"color": ["Black", "Blue"], "pattern": ["Solid"], "garment_type": ["Top", "Dress"]})
    g = Grammar(CharTokenizer(), sc, eos=0)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(40):
        out: list[int] = []
        while not out or out[-1] != 0:
            out.append(int(rng.choice(g.allowed(out))))
        text = "".join(map(chr, out[:-1]))
        assert sc.parse(text) is not None, text
        seen.add(text)
    assert len(seen) == 4


def test_schema_rejects_bad_output():
    sc = Schema({"color": ["Black"], "pattern": ["Solid"]})
    assert sc.parse('{"color": "Black", "pattern": "Solid"}')
    for bad in ('{"color": "Red", "pattern": "Solid"}', '{"color": "Black"}', "Black", '{"color": "Black", "pattern": 1}', "[1]"):
        assert sc.parse(bad) is None


def test_split_keeps_variants_together():
    code = np.repeat(np.arange(5000), 3)
    s = split(code)
    assert (s.reshape(-1, 3) == s.reshape(-1, 3)[:, :1]).all()
    assert abs((s == 0).mean() - 0.8) < 0.03

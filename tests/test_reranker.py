import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mfr.reranker.llm import tune  # noqa: E402


def test_interrupted_tuning_ends_where_an_uninterrupted_run_does(tmp_path):
    x = torch.randn(400, 5, generator=torch.Generator().manual_seed(0))

    def job(ckpt, stop_at=None):
        torch.manual_seed(1)
        rng, w, calls = np.random.default_rng(0), torch.zeros(5, requires_grad=True), []
        drop = torch.nn.Dropout(0.3)

        def loss_of(r):
            if stop_at is not None and len(calls) == stop_at:
                raise KeyboardInterrupt
            calls.append(r)
            return (drop(x[r]) @ w - x[r].sum() + rng.normal()) ** 2

        log = tune([w], loss_of, rng.permutation(400), rng, ckpt, lr=0.05, accum=8)
        return w.detach(), log, len(calls)

    full, log, _ = job(tmp_path / "a.pt")
    with pytest.raises(KeyboardInterrupt):
        job(tmp_path / "b.pt", stop_at=333)
    again, log2, calls = job(tmp_path / "b.pt")
    assert calls == 200  # carried on from the checkpoint at 200
    assert torch.equal(full, again) and full.abs().sum() > 0
    assert [e["loss"] for e in log] == [e["loss"] for e in log2]

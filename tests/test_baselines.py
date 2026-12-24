import numpy as np

from mfr.baselines.simple import fill
from mfr.data.load import History


def test_fill_drops_repeats_and_keeps_order():
    out = fill(np.array([[5, 5, -1, 2], [-1, -1, -1, -1]]), np.array([2, 9, 5, 1]), 4)
    assert out.tolist() == [[5, 2, 9, 1], [2, 9, 5, 1]]


def test_history_is_right_aligned_and_shifted():
    h = History(np.array([0, 3]), np.array([3, 3]), np.array([4, 0, 7]), np.array([1, 2, 9]), np.zeros(3),
                np.array([0, 0, 0]))
    items, days = h.last(np.array([0, 1]), 2)
    assert items.tolist() == [[1, 8], [0, 0]]
    assert days.tolist() == [[2, 9], [-1, -1]]


def test_history_before_never_shows_the_future():
    h = History(np.array([0, 3]), np.array([3, 4]), np.array([4, 0, 7, 5]), np.array([1, 2, 9, 9]), np.zeros(4),
                np.array([0, 0, 0, 1]))
    items, days = h.before(9).last(np.array([0, 1]), 3)
    assert items.tolist() == [[0, 5, 1], [0, 0, 0]]
    assert days.max() < 9


def test_own_products_replace_the_weakest_candidates():
    from mfr.retrieval.merge import add_own

    unit = np.eye(8, dtype=np.float32)
    user = np.arange(8, dtype=np.float32)
    ids, scores = add_own(np.array([7, 6, 5, 4]), np.array([7.0, 6, 5, 4]), np.array([6, 1, -1, 1]), user, unit)
    assert sorted(ids) == [1, 5, 6, 7] and (scores == ids).all()  # 6 kept once, 4 dropped, 1 scored
    ids, scores = add_own(np.array([7, 6, 5, 4]), np.array([7.0, 6, 5, 4]), np.array([4, 0]), user, unit)
    assert sorted(ids) == [0, 4, 6, 7] and (scores == ids).all()  # 4 was last but is the shopper's own

import numpy as np

from model.features import label_direction
from model.predict import walk_forward_folds


def test_walk_forward_folds_have_no_label_overlap():
    n, k, gap = 5000, 10, 20
    pos = np.arange(60, n - gap, 3)
    t = np.linspace(0, 100, n)
    folds = walk_forward_folds(pos, n, t, n_blocks=6, gap=gap)
    assert len(folds) == 5
    for f in folds:
        test_start = f.test_pos.min()
        assert f.train_pos.max() + k < test_start          # last train label ends before test
        assert test_start - f.train_pos.max() >= gap
        assert f.t_cut <= t[test_start]                     # Hawkes fit sees only pre-gap events
        assert np.intersect1d(f.train_pos, f.test_pos).size == 0


def test_labels_look_exactly_k_events_ahead():
    ev = {"bid": np.array([10, 10, 11, 11, 10]), "ask": np.array([11, 11, 12, 12, 11])}
    y = label_direction(ev, 2)
    assert list(y) == [2, 2, 0, -1, -1]       # up, up, down, undefined x2

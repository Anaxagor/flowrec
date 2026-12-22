"""Cross-check the C++ catalogue sweep against pairwise dominance and front peeling."""

import numpy as np
import torch

from scripts.beauty_conditional.pareto_cache import ranker, targets


def test_ties_masked_items_and_layers(tmp_path):
    rng = np.random.default_rng(42)
    v = np.repeat(np.arange(6), 5)
    sweep = ranker(tmp_path, v)
    for s in [v, -v, np.zeros_like(v), *rng.integers(0, 7, (64, len(v)))]:
        ok = rng.random(len(v)) > 0.2
        a, b = s[:, None], v[:, None]
        dominates = ((a >= s) & (b >= v) & ((a > s) | (b > v)) & ok[:, None] & ok)
        count = (dominates.sum(axis=0) + 1) * ok
        depth = np.zeros_like(count)
        todo = ok.copy()
        layer = 0
        while todo.any():
            layer += 1
            front = todo & ~dominates[todo].any(axis=0)
            assert front.any()
            depth[front] = layer
            todo[front] = False
        actual = sweep(s, ok)
        np.testing.assert_array_equal(actual, [count, depth])
        q = targets(actual, "cpu")
        torch.testing.assert_close(q.sum(dim=1), torch.ones(2, dtype=torch.float64))
        assert not q[:, ~ok].any()
        assert (q[:, ok] > 0).all()
        assert torch.all(q[0, dominates.nonzero()[0]] > q[0, dominates.nonzero()[1]])

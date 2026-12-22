import numpy as np
from scripts.beauty_conditional.diagnostics.pareto_sampler import pareto_target, sample, prefix_flows
from scripts.beauty_conditional.diagnostics.layer_reference import target


def test_reference_marginals():
    x = [(0.9, 0.2), (0.85, 0.5), (0.7, 0.9), (0.6, 0.4)]
    for mode in ("layers", "sequential", "ray"):
        q = target(x, 3, mode, 0.5)
        np.testing.assert_allclose(sum(q), 1)
        assert q[-1] == 0 if mode != "sequential" else q[-1] >= 0


def test_conditional_sid_sampling():
    s = [0.95, 0.85, 0.7, 0.6]
    v = [0.2, 0.5, 0.9, 0.4]
    sid = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])
    valid = [True] * 4
    np.testing.assert_allclose(pareto_target(s, v, valid), np.array([2, 3, 4, 0]) / 9)
    np.testing.assert_allclose(pareto_target(s, v, valid, "uniform"), [1 / 3, 1 / 3, 1 / 3, 0])
    rng = np.random.default_rng(42)
    assert sorted(sample(s, v, valid, sid, rng, 4)) == [0, 1, 2]
    assert sorted(sample(s, v, valid, sid, rng, 4, refresh=True)) == [0, 1, 2, 3]
    for _ in range(120):
        n = 20
        s = rng.integers(1, 9, n)
        v = rng.integers(1, 9, n)
        ok = rng.random(n) < 0.85
        dom = (s[:, None] >= s) & (v[:, None] >= v) & ((s[:, None] > s) | (v[:, None] > v))
        front = ok & ~dom[ok].any(axis=0)
        q = pareto_target(s, v, ok)
        np.testing.assert_array_equal(q > 0, front)
        np.testing.assert_allclose(pareto_target(s, v, ok, "uniform"), front / front.sum())
        exact = np.zeros(n)
        for t in range(1, int(v[ok].max()) + 1):
            valid = ok & (v >= t)
            winners = valid & (s == s[valid].max())
            winners &= v == v[winners].max()
            exact += winners / winners.sum() / v[ok].max()
        np.testing.assert_allclose(q, exact)
        f, leaf = prefix_flows(q, np.array([(i // 5, i % 5) for i in range(n)]))
        for path, i in leaf.items():
            p = 1
            for j, t in enumerate(path):
                children = f[path[:j]]
                p *= children[t] / sum(children.values())
            np.testing.assert_allclose(p, q[i])

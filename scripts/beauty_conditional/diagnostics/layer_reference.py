"""Small-catalog reference only. Two positive objectives, unique item ids."""

from math import atan2, cos, sin, pi, log2, isclose


def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def front(x, pool):
    return [i for i in pool if not any(dominates(x[j], x[i]) for j in pool)]


def nsga(x, k):
    if not 1 <= k <= len(x):
        raise ValueError("Invalid slate size")
    pool = list(range(len(x)))
    keep = []
    while len(keep) < k:
        f = front(x, pool)
        d = dict.fromkeys(f, 0.0)
        for c in range(2):
            order = sorted(f, key=lambda i: (x[i][c], i))
            a = [x[i][c] for i in order]
            d[order[0]] = d[order[-1]] = float("inf")
            if a[-1] > a[0]:
                for t in range(1, len(a) - 1):
                    d[order[t]] += (a[t + 1] - a[t - 1]) / (a[-1] - a[0])
        keep.extend(sorted(f, key=lambda i: (-d[i], -x[i][0], i))[: k - len(keep)])
        pool = [i for i in pool if i not in f]
    return keep


def target(x, k, mode, w):
    assert 0 <= w <= 1 and 1 <= k <= len(x) and all(min(p) > 0 for p in x)
    assert mode in ("ray", "layers", "sequential")
    pool = nsga(x, k) if mode == "layers" else list(range(len(x)))
    count = 1 if mode == "ray" else k
    # Pairwise switches of min(S/cos,V/sin). Break equal scores by S, V, id.
    cuts = sorted({0.0, 1.0} | {2 * atan2(x[i][1], x[j][0]) / pi for i in pool for j in pool})
    q = [0.0] * len(x)
    weights = [1 / log2(r + 2) for r in range(count)]
    if mode == "sequential":
        parents = {i: {j for j in pool if dominates(x[j], x[i])} for i in pool}
    for a, b in zip(cuts, cuts[1:]):
        theta = (a + b) * pi / 4

        def key(i):
            s, v = x[i]
            return -min(s / cos(theta), v / sin(theta)), -s, -v, i

        order = sorted(pool, key=key)[:count]
        if mode == "sequential":
            seen = set()
            for i in order:
                assert parents[i] <= seen
                seen.add(i)
        mass = (b - a) * (2 * w + (1 - 2 * w) * (a + b))
        for t, i in enumerate(order, 1):
            q[i] += mass * weights[t - 1] / sum(weights)
    assert isclose(sum(q), 1.0) and min(q) >= 0
    return q

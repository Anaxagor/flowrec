"""NumPy reference, exact teacher policy. All indices are zero-based catalog rows.
sid must have one unique, fixed-length token tuple per item. No learned decoder here.
"""

import numpy as np


def pareto_target(scores, novelty, eligible, mode="threshold"):
    s = np.asarray(scores, dtype=float)
    v = np.asarray(novelty, dtype=float)
    ok = np.asarray(eligible, dtype=bool)
    if s.ndim != 1 or s.shape != v.shape or s.shape != ok.shape or not ok.any():
        raise ValueError("Need aligned vectors and at least one eligible item")
    if not (np.isfinite(s[ok]).all() and np.isfinite(v[ok]).all()) or np.min(v[ok]) < 0:
        raise ValueError("Invalid scores, novelty must be finite and nonnegative")
    ix = np.flatnonzero(ok)
    ix = ix[np.lexsort((-v[ix], -s[ix]))]
    a, b = s[ix], v[ix]
    start = np.r_[0, np.flatnonzero((a[1:] != a[:-1]) | (b[1:] != b[:-1])) + 1]
    mult = np.diff(np.r_[start, len(ix)])
    z = b[start]
    prev = np.r_[-np.inf, np.maximum.accumulate(z)[:-1]]
    on = z > prev
    if mode == "uniform":
        mass = on.astype(float) * mult
    elif mode == "threshold":
        mass = np.maximum(0, z - np.maximum(prev, 0))
        if mass.sum() == 0:
            mass = on.astype(float) * mult
    else:
        raise ValueError("mode must be uniform or threshold")
    q = np.zeros(len(s))
    q[ix] = np.repeat(mass / mult, mult)
    return q / q.sum()


def prefix_flows(q, sid):
    q = np.asarray(q, dtype=float)
    ids = np.asarray(sid)
    if q.ndim != 1 or ids.ndim != 2 or len(ids) != len(q) or not np.isclose(q.sum(), 1.0) or np.any(q < 0):
        raise ValueError("Invalid SID dimensions or probabilities")
    children = {}
    leaf = {}
    for i in np.flatnonzero(q):
        prefix = ()
        for token in ids[i]:
            branch = children.setdefault(prefix, {})
            branch[token] = branch.get(token, 0.0) + q[i]
            prefix = prefix + (token,)
        if prefix in leaf:
            raise ValueError("SID collision")
        leaf[prefix] = int(i)
    return children, leaf


def sample_sid(children, leaf, rng):
    prefix = ()
    while prefix not in leaf:
        branch = children[prefix]
        tokens = list(branch)
        weights = np.asarray(list(branch.values()))
        prefix = prefix + (tokens[rng.choice(len(tokens), p=weights / weights.sum())],)
    return leaf[prefix]


def sample(scores, novelty, eligible, sid, rng, k=1, mode="threshold", refresh=False):
    """False: strict original front, may return fewer than k. True: residual front."""
    ok = np.array(eligible, dtype=bool, copy=True)
    result = []
    q = pareto_target(scores, novelty, ok, mode)
    for j in range(k):
        if j and refresh and ok.any():
            q = pareto_target(scores, novelty, ok, mode)
        if q.sum() <= 0 or not ok.any():
            break
        f, leaf = prefix_flows(q / q.sum(), sid)
        i = sample_sid(f, leaf, rng)
        result.append(i)
        ok[i] = False
        q[i] = 0
    return result

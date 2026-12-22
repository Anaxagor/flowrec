"""Control for first SID and exact training frequency when ranking random replacements."""

import numpy as np


def rerank(draws, scores, forbidden, group, pop):
    """Rank warm items within matched strata, keeping all cold draws fixed.

    draws has shape [users, draws, k] in recommendation order. All arrays use
    one-based item IDs including a column for padding. forbidden is a matrix
    of IDs containing history and the original list. Call on batches.
    """
    draws, scores, forbidden, group, pop = map(np.asarray, (draws, scores, forbidden, group, pop))
    if (
        draws.ndim != 3
        or forbidden.ndim != 2
        or len(draws) != len(forbidden)
        or scores.shape != (len(draws), len(group))
        or pop.shape != group.shape
        or group.ndim != 1
        or not np.issubdtype(draws.dtype, np.integer)
        or not np.issubdtype(forbidden.dtype, np.integer)
        or draws.min() < 1
        or draws.max() >= len(group)
        or (forbidden < 0).any()
        or (forbidden >= len(group)).any()
    ):
        raise ValueError("Expected matched arrays with valid one-based item IDs")
    if (np.diff(np.sort(draws, axis=2), axis=2) == 0).any():
        raise ValueError("Duplicated replacement")
    _, key = np.unique(np.stack((group, pop), axis=1), axis=0, return_inverse=True)
    key = key.reshape(-1)
    support = np.broadcast_to(pop > 0, scores.shape).copy()
    users = np.arange(len(draws))[:, None]
    support[users, forbidden] = False
    support[:, 0] = False
    slots = key[draws]
    r, item = np.nonzero(support)
    if not np.isfinite(scores[r, item]).all():
        raise ValueError("Nonfinite score on warm support")
    g = key[item]
    order = np.lexsort((item, -scores[r, item], g, r))
    r, item, g = r[order], item[order], g[order]
    k = draws.shape[-1]
    lut = np.zeros((len(draws), key.max() + 1, k), dtype=draws.dtype)
    if len(r):
        first = np.r_[True, (np.diff(r) != 0) | (np.diff(g) != 0)]
        j = np.arange(len(r))
        rank = j - np.maximum.accumulate(np.where(first, j, 0))
        keep = rank < k
        lut[r[keep], g[keep], rank[keep]] = item[keep]
    out = draws.copy()
    for pos in range(k):
        earlier = (slots[:, :, :pos] == slots[:, :, pos, None]).sum(2)
        winner = lut[users, slots[:, :, pos], earlier]
        warm = pop[draws[:, :, pos]] > 0
        if not winner[warm].all():
            raise ValueError("Not enough eligible items in a matched stratum")
        out[:, :, pos] = np.where(warm, winner, draws[:, :, pos])
    return out

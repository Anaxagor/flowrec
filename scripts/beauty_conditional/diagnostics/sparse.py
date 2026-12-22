"""CPU teacher probes. Global sparsemax and recursive quadratic Tsallis are different models."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_expit, softmax, entr

from .oracle import trie


def sparsemax(logits, temperature=1.0):
    """Project each row onto the simplex. Minus infinity marks an excluded item."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or not (np.isfinite(temperature) and temperature > 0) or not np.isfinite(z.max(1)).all():
        raise ValueError("Each row needs finite support and a positive temperature")
    z = (z - z.max(1, keepdims=True)) / temperature
    ordered = np.sort(z, axis=1)[:, ::-1]
    cumulative = np.cumsum(np.where(np.isfinite(ordered), ordered, 0.0), axis=1)
    k = (np.arange(1, z.shape[1] + 1) * ordered > cumulative - 1).sum(1)
    threshold = (cumulative[np.arange(len(k)), k - 1] - 1) / k
    return np.maximum(z - threshold[:, None], 0.0)


def match_entropy(scores, power=8.0):
    """Fit one temperature per teacher on calibration histories, without target labels."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x.max(1)).all():
        raise ValueError("Expected masked SASRec logits")
    logrel = np.where(np.isfinite(x), np.maximum(log_expit(x), np.log(1e-6)), -np.inf)
    target = entr(softmax(power * logrel, axis=1)).sum(1).mean()

    def solve(fn):
        offset = lambda log_t: entr(fn(np.exp(log_t))).sum(1).mean() - target
        return float(np.exp(brentq(offset, -15.0, 14.0, xtol=1e-7)))

    return {
        "entropy": float(target),
        "exp": solve(lambda t: softmax(x / t, axis=1)),
        "sparse": solve(lambda t: sparsemax(logrel, t)),
    }


def tsallis(q, p, par, n, beta=0.5):
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Expected positive beta")
    idx = np.flatnonzero(p)
    idx = idx[np.lexsort((-q[idx], par[idx]))]
    g = par[idx]
    first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]

    def csum(z):
        u = np.r_[0, np.cumsum(z)]
        return u[1:] - np.repeat(u[first], np.diff(np.r_[first, len(z)]))

    x = q[idx]
    w = p[idx]
    nu = (csum(w * x) - 2 * beta) / csum(w)
    threshold = np.maximum.reduceat(nu, first)
    ratios = np.zeros_like(q)
    ratios[idx] = np.maximum(x - np.repeat(threshold, np.diff(np.r_[first, len(x)])), 0) / (2 * beta)
    prob = p * ratios
    den = np.bincount(par, weights=prob, minlength=n)
    assert np.max(np.abs(den[g] - 1)) < 2e-6
    prob[idx] /= den[g]
    vf = np.bincount(par, weights=prob * q - beta * p * (ratios - 1) ** 2, minlength=n)
    return vf, prob


def tsallis_items(utility, eligible, sid, beta=0.5):
    """Uniform eligible-item reference. Solve all prefixes backwards, propagate forwards."""
    util = np.asarray(utility, dtype=float)
    ok = np.asarray(eligible, dtype=bool)
    ids = np.asarray(sid)
    if (
        ids.ndim != 2
        or len(ids) != len(util)
        or util.shape != ok.shape
        or not ok.any()
        or not np.isfinite(util[ok]).all()
        or len(np.unique(ids, axis=0)) != len(ids)
    ):
        raise ValueError("Invalid SID catalog or eligible set")
    tree = trie(ids)
    order = np.argsort(tree[-1][0])
    counts = [ok[order].astype(float)]
    for _, _, first in reversed(tree):
        counts.insert(0, np.add.reduceat(counts[0], first))
    value = np.where(ok, util, 0.0)[order]
    steps = []
    for j in reversed(range(len(tree))):
        _, par, _ = tree[j]
        p = counts[j + 1] / np.maximum(counts[j][par], 1)
        value, prob = tsallis(value, p, par, len(counts[j]), beta)
        steps.insert(0, prob)
    q = np.ones(1)
    for (_, par, _), probs in zip(tree, steps):
        q = q[par] * probs
    return q[tree[-1][0]]

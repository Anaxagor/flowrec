"""Reference model for an ordered Pareto slate with a single hidden angle per list.

All item IDs are one-based. The teacher runs offline. The sampler sees only
TIGER, omega, the history and the static SID trie. No beam or teacher scores.
"""
from dataclasses import dataclass

import numpy as np
import torch

from scripts.beauty_conditional.train import unique_history, weighted_sft


def mass(lo, hi, omega):
    """Integral of 2 [omega (1-u) + (1-omega) u] from lo to hi on [0,1]."""
    return (hi-lo) * (omega * (2-hi-lo) + (1-omega) * (hi+lo))


@dataclass
class SlateTeacher:
    """One history, sorted by descending S, descending V, then ascending ID.

    The caller may use all eligible items, or the exact band with fewer than
    K strict dominators computed by sequential_front.build_band.
    """
    ids: np.ndarray
    s: np.ndarray
    v: np.ndarray

    def __post_init__(self):
        ids = np.asarray(self.ids, dtype=np.int64)
        s, v = (np.asarray(z, dtype=np.float64) for z in (self.s, self.v))
        if (ids.ndim != 1 or not len(ids) or s.shape != ids.shape or v.shape != ids.shape
                or np.unique(ids).size != ids.size or (ids <= 0).any()
                or not (np.isfinite(s) & np.isfinite(v) & (s > 0) & (v > 0)).all()):
            raise ValueError("Expected distinct eligible IDs and positive finite scores")
        order = np.lexsort((ids, -v, -s))
        self.ids, self.s, self.v = ids[order], s[order], v[order]

    def choices(self, prefix=(), lo=0., hi=1.):
        """Return (row indices, lower cuts, upper cuts) with positive interval width.

        Prefix elements index this sorted table. Strict record highs in V choose
        just the first of tied (S,V) points. Its copies can win after removal.
        """
        remaining = self.v.copy()
        remaining[list(prefix)] = 0.
        front = np.flatnonzero(remaining > np.maximum.accumulate(np.r_[0., remaining[:-1]]))
        if not len(front) or not 0 <= lo < hi <= 1:
            raise ValueError("No feasible continuation")
        cuts = np.arctan2(self.v[front[:-1]], self.s[front[1:]]) * (2 / np.pi)
        a = np.maximum(np.r_[0., cuts], lo)
        b = np.minimum(np.r_[cuts, 1.], hi)
        keep = a < b
        return front[keep], a[keep], b[keep]

    def draw(self, omega, rng, k=10):
        """One ordered list plus the *conditional* next-item targets on its path."""
        if not 0 <= omega <= 1 or not 1 <= k <= len(self.ids):
            raise ValueError("Invalid weight or slate length")
        prefix, lo, hi = (), 0., 1.
        q = np.zeros((k, len(self.ids)), dtype=np.float64)
        for t in range(k):
            idx, a, b = self.choices(prefix, lo, hi)
            prob = mass(a, b, omega) / mass(lo, hi, omega)
            prob /= prob.sum()
            q[t, idx] = prob
            # Conditional draws are equivalent in law to one shared latent ray.
            j = rng.choice(len(idx), p=prob)
            prefix += (int(idx[j]),)
            lo, hi = a[j], b[j]
        return self.ids[list(prefix)], q

    def leaves(self, k=10):
        """Enumerate positive-width slate intervals for small reference audits."""
        if not 1 <= k <= len(self.ids):
            raise ValueError("Invalid slate length")
        def visit(prefix, lo, hi):
            if len(prefix) == k:
                yield prefix, lo, hi
                return
            for i, a, b in zip(*self.choices(prefix, lo, hi)):
                yield from visit(prefix+(int(i),), a, b)
        yield from visit((), 0., 1.)


def slate_losses(model, trie, batch, teachers, rng, k=10):
    """Teacher-forced reference SFT + auxiliary losses before lambda weighting.

    A single causally shifted string contains the K fixed-width SIDs. The gold
    next-item SFT prompt stays independent of that synthetic list.
    """
    omega = batch["omega"].detach().cpu().numpy()
    if len(teachers) != len(omega):
        raise ValueError("One teacher per history")
    device = trie.tokens.device
    history = unique_history(batch)
    for teacher, seen in zip(teachers, history.cpu().numpy()):
        if (teacher.ids > trie.n).any() or np.isin(teacher.ids, seen).any():
            raise ValueError("All teacher candidates must be eligible catalog items")
    items, probs = zip(*(t.draw(float(w), rng, k) for t, w in zip(teachers, omega)))
    items = torch.as_tensor(np.stack(items), device=device)
    encoded = model.encoded_batch(batch)
    gold = batch["target_token_ids"]
    scores = model.candidate_token_logits(encoded, candidate_token_ids=gold[:, None])[:, 0]
    sft = weighted_sft(scores, gold, batch["target_token_mask"], scores.new_ones(len(items)))
    path = trie.tokens[items]
    logits = model.candidate_token_logits(encoded, candidate_token_ids=path.flatten(1)[:, None])
    logits = logits.reshape(*path.shape, -1)
    # Materialize just one rank at a time for the existing Known-Flow routine.
    target = np.zeros((len(items), trie.n), dtype=np.float64)
    terms = []
    for t in range(k):
        for row, teacher in enumerate(teachers):
            target[row, teacher.ids-1] = probs[row][t]
        q = torch.tensor(target, device=device)
        excluded = torch.cat((history, items[:, :t]), 1)
        _, _, ce = trie.transitions(logits[:, t:t+1], items[:, t:t+1], excluded, q)
        terms.append(ce.mean())
    return sft, torch.stack(terms).mean()


@torch.inference_mode()
def sample_slate(model, trie, batch, k=10, *, generator=None, first_items=None):
    """Exact ancestral draws from locally masked token probabilities at T=1.

    Simple reference implementation. Cache the history once, recompute the
    causal decoder prefix for each token, and restart only the trie per item.
    For a diagnostic only, supply a fixed first item per row to sample slots 2..K.
    """
    history = unique_history(batch)
    if k < 1 or (trie.n - history.ne(0).sum(1) < k).any():
        raise ValueError("Insufficient eligible items")
    n, width = len(history), len(trie.edges)
    tokens = history.new_zeros(n, 1, k * width)
    items = history.new_empty(n, k)
    start = 0
    if first_items is not None:
        first = torch.as_tensor(first_items, device=history.device)
        if (first.shape != (n,) or first.dtype != torch.long
                or ((first <= 0) | (first > trie.n)).any() or (history == first[:, None]).any()):
            raise ValueError("Expected one eligible first item per row")
        items[:, 0] = first
        tokens[:, 0, :width] = trie.tokens[first]
        start = 1
    encoded = model.encoded_batch(batch)
    for t in range(start, k):
        excluded = torch.cat((history, items[:, :t]), 1)
        parents = history.new_zeros(n, 1)
        for d in range(width):
            j = t * width + d
            logits = model.candidate_token_logits(encoded, candidate_token_ids=tokens[:, :, :j+1])[:, :, -1]
            labels, children, legal = trie.branches(d, parents, excluded)
            scores = logits.gather(-1, labels).masked_fill(~legal, -torch.inf)
            choice = torch.multinomial(scores[:, 0].softmax(-1), 1, generator=generator)
            tokens[:, :, j] = labels.gather(2, choice[:, :, None]).squeeze(2)
            parents = children.gather(2, choice[:, :, None]).squeeze(2)
        items[:, t] = trie.leaf_items[parents[:, 0]]
    return items

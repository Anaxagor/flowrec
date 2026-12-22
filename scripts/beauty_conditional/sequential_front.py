"""Known-flow targets for a sequential Pareto list on Beauty.

One direction is shared by all ten positions. The target item is a random
position, discounted as DCG. All item IDs stored here are one-based, pad=0.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
import math

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts.beauty_conditional.pareto_cache import ranker
from scripts.beauty_conditional.train import (
    _move, dense_target, eligible_mask, log_components, teacher_scores, unique_history, weighted_sft,
)

K = 10
DRAWS = 3
CELLS = [("ray", "prefix_ce"), ("integrated", "prefix_ce"), ("F1", "prefix_ce")]
STUDIES = {"prefix_ce": CELLS, "db": [(reward, "db") for reward, _ in CELLS]}


def discounts(like):
    a = torch.arange(2, K + 2, device=like.device, dtype=torch.float64).log2().reciprocal()
    return a / a.sum()


def integral(s, v):
    """Exact endpoint masses. Rows are sorted by (-S,-V,id), zero padded.

    At the ray through i its best possible rank is 1 + d (including earlier
    identical points). Earlier, less novel rivals j outrank i until atan(Vj/Si).
    Later, more novel rivals overtake it after atan(Vi/Sj). Thus rank <= r
    on a single interval, bounded by the (r-d)-th largest rival on each side.
    """
    valid = s > 0
    pos = torch.arange(s.size(1), device=s.device)
    earlier = (pos[None, :] < pos[:, None]) & valid[:, None, :]
    later = (pos[None, :] > pos[:, None]) & valid[:, None, :]
    higher_v = v[:, None, :] > v[:, :, None]
    lower_v = v[:, None, :] < v[:, :, None]
    d = (earlier & ~lower_v).sum(-1)
    order = pos[:K] - d.unsqueeze(-1)
    left = torch.where(earlier & lower_v, v[:, None, :], 0.).topk(K).values
    right = torch.where(later & higher_v, s[:, None, :], 0.).topk(K).values
    at = order.clamp_min(0)
    lo = torch.atan2(left.gather(2, at), s.unsqueeze(-1)) * (2 / math.pi)
    hi = torch.atan2(v.unsqueeze(-1), right.gather(2, at)) * (2 / math.pi)
    width = torch.where((order >= 0) & valid.unsqueeze(-1), hi - lo, 0.)
    # E[a_rank] = sum_r (a_r - a_{r+1}) P(rank <= r).
    a = discounts(s)
    coeff = a - torch.cat((a[1:], a.new_zeros(1)))
    q0 = (width * (hi + lo) * coeff).sum(-1)
    q1 = (width * (2 - hi - lo) * coeff).sum(-1)
    for q in (q0, q1):
        if not (q >= 0).all():
            raise ValueError("Invalid integrated mass")
        torch.testing.assert_close(q.sum(1), q.new_ones(len(q)), atol=1e-11, rtol=0.)
    return q0, q1


def direct(s, v, w):
    theta = ((1 - w.double()) * (math.pi / 2))[:, None]
    score = torch.minimum(s / theta.cos().clamp_min(1e-15), v / theta.sin().clamp_min(1e-15))
    score = torch.where((w == 0)[:, None], v, torch.where((w == 1)[:, None], s, score))
    order = score.argsort(dim=1, descending=True, stable=True)[:, :K]
    return torch.zeros_like(s).scatter_(1, order, discounts(s).expand_as(order))


class Band(NamedTuple):
    ids: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor
    q0: torch.Tensor
    q1: torch.Tensor

    def target(self, name, idx, w, n):
        if name == "ray":
            prob = direct(self.s[idx], self.v[idx], w)
        elif name == "integrated":
            prob = torch.lerp(self.q0[idx], self.q1[idx], w.double()[:, None])
        else:
            raise ValueError(name)
        return prob.new_zeros((len(idx), n + 1)).scatter_add_(1, self.ids[idx], prob)[:, 1:]


@torch.no_grad()
def build_band(inputs, batches, n, device):
    """One deterministic pass. A point with >= K dominators can never enter top K."""
    novelty = inputs.novelty[1:].to(device)
    v = novelty.double().clamp_min(1e-6)
    ids, values = [], []
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool:
        rank = ranker(Path(tmp), v.cpu().numpy())
        for data in batches:
            b = _move(data, device)
            log_s, _ = log_components(teacher_scores(inputs.teacher, b), novelty, tau=1)
            s = log_s.exp()
            allowed = eligible_mask(unique_history(b), len(v))
            rows = pool.map(rank, s.cpu().numpy(), allowed.cpu().numpy())
            # The existing ranker returns 0 for history, otherwise 1 + number of dominators.
            ranks = np.stack([r[0] for r in rows])
            keep = (ranks > 0) & (ranks <= K)
            if np.any(keep.sum(1) < K):
                raise ValueError("Not enough eligible items")
            chosen = pad_sequence([torch.from_numpy(np.flatnonzero(row) + 1) for row in keep],
                                  batch_first=True).to(device)
            ids.append(chosen)
            values.append(torch.nn.functional.pad(s, (1, 0)).gather(1, chosen))
    if sum(map(len, ids)) != n:
        raise ValueError("Incomplete target cache")
    size = max(t.size(1) for t in ids)
    def padded(chunks):
        return torch.cat([torch.nn.functional.pad(t, (0, size - t.size(1))) for t in chunks])
    items, s = padded(ids), padded(values)
    v = torch.nn.functional.pad(v, (1, 0))[items]
    # Stable sorts, least significant key first. Initial order is ascending ID.
    for key in ("v", "s"):
        order = (v if key == "v" else s).argsort(dim=1, descending=True, stable=True)
        items, s, v = (t.gather(1, order) for t in (items, s, v))
    chunks = [integral(a, b) for a, b in zip(s.split(256), v.split(256))]
    q0, q1 = (torch.cat(parts) for parts in zip(*chunks))
    print("Pareto band", n, "max", size, "mean", (items > 0).double().sum(1).mean().item(),
          "mean TV", .5 * (q0-q1).abs().sum(1).mean().item(), flush=True)
    return Band(items, s, v, q0, q1)


def target(inputs, batch, history, band, idx, name, tau):
    w = batch["omega"]
    if name == "F1":
        return dense_target(teacher_scores(inputs.teacher, batch), inputs.novelty[1:].to(w.device),
                            history, w, "F1", tau=tau)
    return band.target(name, idx, w, len(inputs.tokens))


def draw(q, generator=None):
    items = torch.multinomial(q, DRAWS, replacement=True, generator=generator)
    if not (q.gather(1, items) > 0).all():
        raise ValueError("Sampled a zero-flow path")
    return items + 1


def losses(model, trie, batch, history, q, check=False, *, method="prefix_ce"):
    items = draw(q)
    paths = torch.cat((batch["target_token_ids"][:, None], trie.tokens[items]), dim=1)
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    sft = weighted_sft(logits[:, 0], batch["target_token_ids"], batch["target_token_mask"],
                       logits.new_ones(len(paths)))
    # The purchase may have q=0. Only q-sampled prefixes enter the auxiliary loss.
    lp, truth, ce = trie.transitions(logits[:, 1:], items, history, q)
    if check:
        torch.testing.assert_close(q.sum(1), q.new_ones(len(q)))
        assert (q >= 0).all() and not q.masked_select(~eligible_mask(history, trie.n)).any()
        torch.testing.assert_close(truth.sum(-1).exp(), q.gather(1, items-1), rtol=1e-9, atol=1e-14)
    if method == "db":
        # On the SID tree, log P_F(s'|s) should equal log F(s') - log F(s).
        # Every sampled edge has positive flow, even for sparse targets.
        return sft, (lp - truth).square().mean()
    if method == "prefix_ce":
        return sft, ce.mean()
    raise ValueError(method)

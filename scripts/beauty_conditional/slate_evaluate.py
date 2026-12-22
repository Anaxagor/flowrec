"""Sampled validation. The Pareto band is used only *after* decoding or in the forced-start diagnostic."""
import numpy as np
import torch

from scripts.beauty_conditional.classic_full import GRID
from scripts.beauty_conditional.evaluate import hypervolume
from scripts.beauty_conditional.slate_model import draw_slate, intervals
from scripts.beauty_conditional.train import _move, unique_history


def front_stats(items, ids, s, v):
    """Exact dynamic front even after a departure from the teacher's support."""
    selected = items[:, :, None].eq(ids[:, None])
    inside = selected.any(2)
    pos = selected.long().argmax(2)
    si = s.gather(1, pos).masked_fill(~inside, 0)
    vi = v.gather(1, pos).masked_fill(~inside, 0)
    # By transitivity all dominators of a band member belong to the band.
    # An outside item cannot lose all of its >=10 dominators in 9 steps.
    def dominates(a, b):
        return ((a[:, None] >= si[:, :, None]) & (b[:, None] >= vi[:, :, None])
                & ((a[:, None] > si[:, :, None]) | (b[:, None] > vi[:, :, None])))
    d = dominates(s, v).sum(2)
    within = dominates(si, vi)
    hits = inside & (within.tril(-1).sum(2) == d)
    # For a uniform shuffle the item must follow all its dominators.
    shuffled = (inside & (within.sum(2) == d)).double() / (1. + d)
    # An admissible prefix must admit at least one common nonzero-width ray interval.
    removed = (selected.int().cumsum(1) - selected.int()) > 0
    left, right = intervals(s[:, None], v[:, None].masked_fill(removed, 0))
    a = left.gather(2, pos[:, :, None]).squeeze(2).masked_fill(~inside, 1)
    b = right.gather(2, pos[:, :, None]).squeeze(2)
    coherent = a.cummax(1).values < b.cummin(1).values
    return hits, shuffled, coherent


@torch.inference_mode()
def evaluate(model, trie, batches, band, inputs, seed, *, grid=GRID, force_first=False):
    device = trie.tokens.device
    points, outputs = [], []
    for omega in grid:
        rng = torch.Generator(device=device).manual_seed(seed)
        start_rng = torch.Generator(device=device).manual_seed(seed+1)
        offset, lists, gold, users = 0, [], [], []
        for raw in batches:
            batch = _move(raw, device)
            n = len(batch["user_ids"])
            batch["omega"] = torch.full((n,), float(omega), device=device)
            first = None
            if force_first:
                u = torch.rand(n, 1, dtype=torch.double, generator=start_rng, device=device)
                rows = (x[offset:offset+n] for x in band[:3])
                first = draw_slate(*rows, batch["omega"], u)[0][:, 0]
            items = model.sample(trie, batch, rng, first_items=first)
            if ((items.sort(1).values.diff(dim=1) <= 0).any()
                    or (items[:, :, None] == unique_history(batch)[:, None, :]).any()):
                raise ValueError("Invalid sampled list")
            lists.append(items)
            gold.append(batch["target_item_ids"].flatten())
            users.append(batch["user_ids"].flatten())
            offset += n
        top = torch.cat(lists)
        user = torch.cat(users)
        if offset != len(band.ids) or len(user.unique()) != offset:
            raise ValueError("Incomplete validation")
        rows = [front_stats(batch_items, *(x[i:i+len(batch_items)] for x in band[:3]))
                for i, batch_items in zip(range(0, offset, 512), top.split(512))]
        front, shuffled, coherent = (torch.cat(x).double() for x in zip(*rows))
        target = torch.cat(gold)
        hit = (top == target[:, None]).double()
        disc = torch.arange(2, 2+top.shape[1], dtype=torch.double, device=device).log2().reciprocal()
        ndcg = hit * disc
        tail = inputs.tail.to(device)[target]
        suffix = front[:, 1:]
        points.append(dict(
            omega=omega, users=offset, ndcg=ndcg.sum(1).mean().item(), ndcg5=ndcg[:, :5].sum(1).mean().item(),
            hr=hit.sum(1).mean().item(), tail_ndcg=ndcg[tail].sum(1).mean().item() if tail.any() else None,
            novelty=inputs.novelty.to(device)[top].double().mean().item(), coverage=len(top.unique())/trie.n,
            front=front.mean().item(), front_2_10=suffix.mean().item(), shuffled=shuffled.mean().item(),
            front_by_slot=front.mean(0).tolist(), supported_prefix=coherent.mean(0).tolist(),
            supported_2_10=coherent[:, 1:].mean().item()))
        outputs.append(top.cpu().numpy().astype(np.int32))
    tails = [p["tail_ndcg"] for p in points if p["tail_ndcg"] is not None]
    summary = dict(hv=hypervolume([(p["ndcg"], p["novelty"]) for p in points]),
                   tail_ndcg=float(np.mean(tails)) if tails else 0., sampling_seed=seed,
                   forced_first=force_first, points=points)
    return summary, dict(user_id=user.cpu().numpy(), omega=np.array(grid), items=np.stack(outputs))

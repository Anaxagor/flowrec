import torch
from torch import nn

from .scalarization import eligible_mask


def weighted_sft(logits, ids, mask, weights):
    loss = nn.functional.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
    return ((loss * mask).sum(1) / mask.sum(1).clamp_min(1) * weights).mean()


def path_loss(trie, logits, items, history, q, method, check=False):
    """The unique SID path has backward probability one. q is normalized over the catalog."""
    q = q.detach()
    if ((items < 1) | (items > trie.n)).any():
        row, col = ((items < 1) | (items > trie.n)).nonzero()[0].tolist()
        raise ValueError(f"Forbidden SID row={row} item={items[row,col].item()} depth=0")
    target = q.gather(1, items - 1)
    if not ((target > 0) & torch.isfinite(target)).all():
        raise ValueError("Auxiliary path outside positive target mass")
    if check:
        torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]))
        if (q < 0).any() or q.masked_select(~eligible_mask(history, trie.n)).any():
            raise ValueError("Invalid target distribution")
    # TB only needs the terminal mass. Avoid building dense per-prefix targets.
    lp, truth, ce = trie.transitions(logits, items, history, q if method != "tb" or check else None)
    if check:
        torch.testing.assert_close(truth.sum(-1).exp(), target, rtol=1e-9, atol=1e-14)
    if method == "tb":
        return (lp.sum(-1) - target.log()).square().mean()
    if method == "subtb":
        # log q(edge) is the difference of adjacent exact log prefix flows.
        # Uniform SubTB (lambda=1) over all non-empty contiguous SID segments.
        residual = (lp - truth).cumsum(-1)
        prefix = torch.nn.functional.pad(residual, (1, 0))
        start, end = torch.triu_indices(prefix.size(-1), prefix.size(-1), 1, device=lp.device)
        return (prefix[..., end] - prefix[..., start]).square().mean()
    if method == "db":
        return (lp - truth).square().mean()
    if method == "prefix_ce":
        return ce.mean()
    raise ValueError(method)

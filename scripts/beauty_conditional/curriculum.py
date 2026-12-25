"""The four trajectories from one_user.py, vectorized over Beauty histories."""
import torch
from scripts.beauty_conditional.train import eligible_mask, weighted_sft

STEPS = 650  # 10 complete epochs of 65 updates, excluding calibration.
NEGATIVES = 3


def alpha(step):
    # step = number of completed optimizer updates, excluding calibration.
    return -1 + 2 * min(step / STEPS, 1)


@torch.no_grad()
def sample(scores, history, gold, step):
    gold = gold.reshape(-1, 1)
    allowed = eligible_mask(history, scores.size(1))
    allowed.scatter_(1, gold - 1, False)
    proposal = (alpha(step) * scores.double()).masked_fill(~allowed, -torch.inf).softmax(1)
    negatives = torch.multinomial(proposal, NEGATIVES, replacement=False) + 1
    items = torch.cat((gold, negatives), dim=1)
    if (items[:, :, None] == history[:, None, :]).any() or (items.sort(1).values.diff(dim=1) == 0).any():
        raise ValueError("Ineligible or duplicate curriculum item")
    return items


def losses(model, trie, batch, items, history, q, method, check=False):
    paths = trie.tokens[items]
    if not torch.equal(paths[:, 0], batch["target_token_ids"]):
        raise ValueError("Positive SID mismatch")
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    sft = weighted_sft(logits[:, 0], batch["target_token_ids"], batch["target_token_mask"],
                       logits.new_ones(len(paths)))
    # All four trajectories use the full-catalog flow, including the gold path.
    if check:
        torch.testing.assert_close(q > 0, eligible_mask(history, trie.n))
    return sft, path_loss(trie, logits, items, history, q, method, check)


def path_loss(trie, logits, items, history, q, method, check=False):
    """The unique SID path has backward probability one. q is normalized over the catalog."""
    q = q.detach()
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
    if method == "db":
        return (lp - truth).square().mean()
    if method == "prefix_ce":
        return ce.mean()
    raise ValueError(method)

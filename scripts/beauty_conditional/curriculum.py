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
    lp, truth, ce = trie.transitions(logits, items, history, q)
    if check:
        torch.testing.assert_close(q > 0, eligible_mask(history, trie.n))
        torch.testing.assert_close(truth.sum(-1).exp(), q.gather(1, items - 1), rtol=1e-10, atol=1e-14)
    if method == 'db':
        return sft, (lp - truth).square().mean()
    if method == 'prefix_ce':
        return sft, ce.mean()
    raise ValueError(method)

"""Relevance on the first SID edge, geometric preference inside each branch."""
import torch

from scripts.beauty_conditional.train import eligible_mask, log_utility


@torch.no_grad()
def hierarchical_target(trie, history, omega, log_rel, log_nov):
    """Return normalized item flows for the eligible catalogue in item-ID order.

    log_rel and log_nov already include the F1 power and positivity floor.
    The trie maps one-based item IDs to compact first-prefix indices.
    """
    blocked = ~eligible_mask(history, trie.n)
    groups = trie.paths[0][1:].expand_as(log_rel)

    def totals(weights):
        sums = weights.new_zeros((weights.size(0), trie.sizes[0].numel()))
        return sums.scatter_add_(1, groups, weights)

    rel_mass = totals(log_rel.masked_fill(blocked, -torch.inf).softmax(1))
    mixed = log_utility(log_rel, log_nov, omega, "F1").masked_fill_(blocked, -torch.inf).exp_()
    mix_mass = totals(mixed)
    # A fully excluded group has zero mass in both distributions.
    scale = rel_mass / mix_mass.masked_fill_(mix_mass == 0, 1)
    return mixed.mul_(scale.gather(1, groups))

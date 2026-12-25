"""Beam scores conditional on the eligible semantic-ID children."""

import torch


def eligible_log_probs(masked_logits: torch.Tensor) -> torch.Tensor:
    """Keep inactive beam slots impossible, including fully masked rows."""
    dead = masked_logits.isneginf().all(dim=-1, keepdim=True)
    return masked_logits.masked_fill(dead, 0).log_softmax(-1).masked_fill(dead, -torch.inf)


class SIDBeamNormalization:
    """Last HF processor, after catalog and optional history constraints."""

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return eligible_log_probs(scores)

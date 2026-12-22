"""Linear scalarization of raw relevance and novelty, before concentration."""
from scripts.beauty_conditional.train import eligible_mask


def linear_target(scores, novelty, history, omega):
    relevance = scores.double().sigmoid().clamp_min(1e-6)
    v = novelty.double().clamp_min(1e-6)[None, :]
    w = omega.reshape(-1, 1).double()
    mixed = w * relevance + (1 - w) * v
    allowed = eligible_mask(history, novelty.numel())
    return (8 * mixed.log()).masked_fill(~allowed, -float("inf")).softmax(-1)

import math
import torch
from torch import nn


def log_components(scores, novelty, *, tau=8):
    return tau * nn.functional.logsigmoid(scores.double()).clamp_min(math.log(1e-6)), tau * novelty.double().clamp_min(1e-6).log()


def log_utility(rel, nov, omega, formulation, normalizers=None):
    w = omega.reshape(-1, 1).double()
    if formulation == "F3":
        zr, zv = normalizers.unbind(-1)
        return torch.logaddexp(w.log() + rel - zr[:, None], torch.log1p(-w) + nov - zv[:, None])
    if formulation not in ("F1", "F2"):
        raise ValueError("Unknown formulation")
    return w * rel + (1 - w) * nov


def eligible_mask(history, n):
    allowed = torch.ones((history.size(0), n + 1), dtype=torch.bool, device=history.device)
    allowed.scatter_(1, history, False)
    return allowed[:, 1:]


def dense_target(scores, novelty, history, omega, formulation, *, tau=8):
    rel, nov = log_components(scores, novelty[None], tau=tau)
    allowed = eligible_mask(history, novelty.numel())
    if not allowed.any(1).all():
        raise ValueError("No eligible items")
    z = None
    if formulation == "F3":
        z = torch.stack([x.masked_fill(~allowed, -torch.inf).logsumexp(1) for x in (rel, nov)], dim=1)
    utility = log_utility(rel, nov, omega, formulation, z).masked_fill(~allowed, -torch.inf)
    return utility.softmax(dim=-1)

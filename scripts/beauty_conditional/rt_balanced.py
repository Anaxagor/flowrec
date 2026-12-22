"""Full-backbone Beauty LOO ablations for the reference-tilted objective."""

from contextlib import contextmanager
import copy
from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F

from scripts.beauty_conditional.rt21_losses import rt21_proposal, valid_logp
from scripts.beauty_conditional.rt_model import RTConditionalTiger, _active_condition
from scripts.beauty_conditional.train import unique_history


def centered_huber(residual):
    centered = residual - residual.mean(dim=-1, keepdim=True)
    return F.smooth_l1_loss(centered, torch.zeros_like(centered), beta=2.0)


def sample_preferences(size, device, generator):
    mixture, uniform = torch.rand((2, size), device=device, generator=generator)
    return torch.where(mixture < .2, 0., torch.where(mixture >= .8, 1., uniform))


def balanced_loss(model, ref, inputs, trie, batch, omega, teacher_top, joint_top):
    history = unique_history(batch)
    with model.decoder_condition(omega):
        encoded = model.encoded_batch(batch)
        items = rt21_proposal(model, encoded, trie, batch, history, 'rt_vargrad', teacher_top, joint_top)
        log_policy = valid_logp(model.base, encoded, trie, history, items)
    with torch.no_grad():
        log_ref = valid_logp(ref, ref.cache_history_encoding(batch), trie, history, items)
        # Input novelty already stores 1e-6 + (1 - 1e-6) * minmax.
        minmax = (inputs.novelty[items].double() - 1e-6) / (1 - 1e-6)
        log_u = log_ref + 8 * (1 - omega[:, None]) * (.05 + .95 * minmax).log()
    return centered_huber(log_policy - log_u)


def _condition(owner):
    active = _active_condition.get()
    if active is None or active[0] is not owner:
        raise RuntimeError("Adaptive TIGER needs an active decoder condition")
    return active[1]


class _AdaptiveNorm(nn.Module):
    def __init__(self, base, owner, level):
        super().__init__()
        self.base = base
        self.owner = owner
        self.level = level

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        h = self.base(hidden)
        norm, _ = _condition(self.owner)
        scale, shift = norm[:, self.level].to(h.dtype).chunk(2, dim=-1)
        grouped = h.reshape(len(scale), -1, h.size(-1))
        return (grouped * (1 + scale[:, None]) + shift[:, None]).reshape_as(h)


class _AdaptiveHead(nn.Module):
    rank = 16

    def __init__(self, base, owner):
        super().__init__()
        self.base = base
        self.owner = owner
        kwargs = dict(device=base.weight.device, dtype=base.weight.dtype, bias=False)
        self.down = nn.Linear(base.in_features, self.rank, **kwargs)
        self.up = nn.Linear(self.rank, base.out_features, **kwargs)
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        _, gate = _condition(self.owner)
        low = self.down(hidden)
        modulated = low.reshape(len(gate), -1, self.rank) * gate[:, None].to(low.dtype)
        return self.base(hidden) + self.up(modulated.reshape_as(low))


class AdaptiveTiger(RTConditionalTiger):
    """Condition the first RMSNorm of each decoder block and the token head."""

    def __init__(self, reference):
        nn.Module.__init__(self)
        self.base = copy.deepcopy(reference).requires_grad_(True)
        self._owner = object()
        blocks = self.model.decoder.block
        self.num_decoder_layers = len(blocks)
        dim = self.config.d_model
        self.norm_width = 2 * self.num_decoder_layers * dim
        weight = self.model.shared.weight
        self.conditioner = nn.Sequential(
            nn.Linear(2, dim), nn.Tanh(), nn.Linear(dim, self.norm_width + _AdaptiveHead.rank)
        ).to(device=weight.device, dtype=weight.dtype)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)
        for level, block in enumerate(blocks):
            layer = block.layer[0]
            layer.layer_norm = _AdaptiveNorm(layer.layer_norm, self._owner, level)
        self.model.lm_head = _AdaptiveHead(self.model.lm_head, self._owner)

    def conditioning_parameters(self):
        head = self.model.lm_head
        return chain(self.conditioner.parameters(), head.down.parameters(), head.up.parameters())

    @contextmanager
    def decoder_condition(self, omega):
        weight = self.conditioner[0].weight
        w = torch.as_tensor(omega, device=weight.device, dtype=weight.dtype).reshape(-1)
        if not w.numel() or not ((w >= 0) & (w <= 1)).all():
            raise ValueError("omega must contain finite values in [0,1]")
        features = torch.stack([w, 1-w], dim=-1)
        state = self.conditioner(features)
        norm, head = state.split([self.norm_width, _AdaptiveHead.rank], dim=-1)
        # A nonconstant gate at initialization gives the zero-initialized up
        # projection a preference-dependent gradient on the very first step.
        gate = (1 - w[:, None]) * (1 + head.tanh())
        token = _active_condition.set((self._owner, (norm.reshape(len(w), self.num_decoder_layers, -1), gate)))
        try:
            yield
        finally:
            _active_condition.reset(token)

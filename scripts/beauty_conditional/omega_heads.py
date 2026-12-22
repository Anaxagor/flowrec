"""One shared TIGER with uniformly spaced, independent SID output projections."""
import copy
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from scripts.beauty_conditional.rt_model import RTConditionalTiger

_route = ContextVar("omega_output_route", default=None)


class InterpolatedHead(nn.Module):
    def __init__(self, source, count):
        super().__init__()
        if count < 2:
            raise ValueError("At least two heads are required")
        self.heads = nn.ModuleList(copy.deepcopy(source) for _ in range(count))

    @contextmanager
    def condition(self, omega):
        w = torch.as_tensor(omega, dtype=torch.float32, device=self.heads[0].weight.device)
        if w.ndim > 1 or not w.numel() or not ((w >= 0) & (w <= 1)).all():
            raise ValueError("Expected one omega or a vector of values in [0,1]")
        position = w.reshape(-1) * (len(self.heads) - 1)
        if position.numel() == 1:
            # One bracket per evaluation pass, shared by every user and beam.
            x = position.item()
            route = (int(x), x - int(x))
        else:
            # Sparse triangular weights. Exactly one nonzero entry per training history.
            indices = torch.arange(len(self.heads), device=w.device)
            weights = (1 - (position[:, None] - indices).abs()).clamp_min(0)
            route = [(i, ids, weight[ids]) for i, weight in enumerate(weights.T)
                     if (ids := weight.nonzero().flatten()).numel()]
        token = _route.set((self, position.numel(), route))
        try:
            yield
        finally:
            _route.reset(token)

    def forward(self, states):
        active = _route.get()
        if active is None or active[0] is not self:
            raise RuntimeError("Missing omega head scope")
        _, users, route = active
        if users == 1:
            i, t = route
            left = self.heads[i](states)
            return left if t == 0 else torch.lerp(left, self.heads[i + 1](states), t)
        if states.size(0) % users:
            raise ValueError("Cannot group decoder rows by history")
        # TIGER flattens candidates by user. Packed beam groups are also contiguous.
        hidden = states.reshape(users, -1, states.size(-1))
        out = None
        for i, ids, weight in route:
            values = self.heads[i](hidden.index_select(0, ids))
            if out is None:
                out = values.new_zeros(users, *values.shape[1:])
            out.index_add_(0, ids, values * weight.to(values.dtype)[:, None, None])
        return out.reshape(*states.shape[:-1], -1)


class MultiHeadTiger(RTConditionalTiger):
    """Reuse the batch and beam entry points without installing any decoder biases."""
    def __init__(self, base, count=5):
        nn.Module.__init__(self)
        self.base = copy.deepcopy(base).requires_grad_(True)
        if self.model.config.tie_word_embeddings or self.model.shared.weight is self.model.lm_head.weight:
            raise ValueError("Expected an untied TIGER output projection")
        self.model.lm_head = InterpolatedHead(self.model.lm_head, count)

    def conditioning_parameters(self):
        return self.model.lm_head.parameters()

    def decoder_condition(self, omega):
        return self.model.lm_head.condition(omega)

"""Frozen TIGER with gated rank-16 decoder and output-projection adapters."""

import copy
from contextlib import contextmanager

import torch
from torch import nn

from scripts.beauty_conditional.rt_model import RTConditionalTiger, _active_condition, evaluate_grid

__all__ = ["RT22Tiger", "evaluate_grid"]


class _GatedLinear(nn.Module):
    def __init__(self, base, rank, owner, index):
        super().__init__()
        self.base = base
        self.owner = owner
        self.index = index
        kwargs = dict(device=base.weight.device, dtype=base.weight.dtype, bias=False)
        self.A = nn.Linear(base.in_features, rank, **kwargs)
        self.B = nn.Linear(rank, base.out_features, **kwargs)
        nn.init.zeros_(self.B.weight)

    @property
    def weight(self):
        # The T5 FFN checks the output projection dtype before calling it.
        return self.base.weight

    def forward(self, x):
        active = _active_condition.get()
        if active is None or active[0] is not self.owner:
            raise RuntimeError("RT22 decoder requires a model.decoder_condition(omega) scope")
        frozen = self.base(x)
        if active[1] is None:
            return frozen
        scale = active[1][self.index]
        users, _, rank = scale.shape
        if x.size(0) % users:
            raise ValueError(f"{x.size(0)} decoder rows cannot be grouped by {users} omega values")
        low = self.A(x)
        # Candidates, beam groups and token positions are adjacent within a
        # user's rows. Broadcast one rank gate per user without repeating it.
        scaled = low.reshape(users, -1, rank) * scale.to(low.dtype)
        return frozen + self.B(scaled.reshape_as(low))


class RT22Tiger(RTConditionalTiger):
    """Reuse conditioned TIGER's public entry points with a completely frozen backbone."""

    rank = 16

    def __init__(self, reference):
        nn.Module.__init__(self)
        self.base = copy.deepcopy(reference).eval().requires_grad_(False)
        if self.model.lm_head.weight is self.model.shared.weight:
            raise ValueError("RT22 expects the verified TIGER checkpoint's untied output head")
        self._owner = object()
        targets = []
        for block in self.model.decoder.block:
            for attention in (block.layer[0].SelfAttention, block.layer[1].EncDecAttention):
                targets.extend((attention, name) for name in ("q", "k", "v", "o"))
            ffn = block.layer[-1].DenseReluDense
            targets.extend(
                (ffn, name) for name, layer in ffn.named_children() if isinstance(layer, nn.Linear)
            )
        targets.append((self.model, "lm_head"))
        self.num_projections = len(targets)
        for i, (parent, name) in enumerate(targets):
            setattr(parent, name, _GatedLinear(getattr(parent, name), self.rank, self._owner, i))
        dim = self.config.d_model
        weight = self.model.shared.weight
        self.conditioner = nn.Sequential(
            nn.Linear(2, dim), nn.Tanh(), nn.Linear(dim, len(targets) * self.rank)
        )
        self.conditioner.to(device=weight.device, dtype=weight.dtype)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def conditioning_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    @contextmanager
    def decoder_condition(self, omega):
        weight = self.conditioner[0].weight
        w = torch.as_tensor(omega, device=weight.device, dtype=weight.dtype)
        if w.ndim > 1 or not w.numel() or not ((w >= 0) & (w <= 1)).all():
            raise ValueError("omega must be a scalar or nonempty vector in [0,1]")
        w = w.reshape(-1)
        if isinstance(omega, (float, int)) and omega == 1:
            scale = None
        else:
            features = torch.stack((w, 1 - w), dim=-1)
            raw = self.conditioner(features).reshape(len(w), self.num_projections, self.rank)
            gates = (1 - w[:, None, None]) * (1 + raw.tanh())
            scale = gates.unsqueeze(2).unbind(dim=1)
        token = _active_condition.set((self._owner, scale))
        try:
            yield
        finally:
            _active_condition.reset(token)


class _ConditionedLMHead(nn.Module):
    """Apply FiLM after the decoder's final RMSNorm and add rank-16 logits."""

    rank = 16

    def __init__(self, linear, owner):
        super().__init__()
        self.linear = linear
        self.owner = owner
        options = dict(device=linear.weight.device, dtype=linear.weight.dtype, bias=False)
        self.down = nn.Linear(linear.in_features, self.rank, **options)
        self.up = nn.Linear(self.rank, linear.out_features, **options)
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.linear.weight

    def forward(self, states):
        active = _active_condition.get()
        if active is None or active[0] is not self.owner:
            raise RuntimeError("RT22 head requires a decoder_condition scope")
        gamma, beta, gate = active[2]
        users = len(gamma)
        if states.size(0) % users:
            raise ValueError("Decoder rows do not align with preferences")
        grouped = states.reshape(users, -1, states.size(-1))
        modulated = grouped * (1 + gamma[:, None].to(states.dtype)) + beta[:, None].to(states.dtype)
        low = self.down(grouped)
        residual = self.up(low * gate[:, None].to(low.dtype))
        return self.linear(modulated.reshape_as(states)) + residual.reshape(*states.shape[:-1], -1)


class RT22ConditionalTiger(RTConditionalTiger):
    """Full-backbone RT22. Keep the same decoder biases in both ablation arms."""

    def __init__(self, reference, *, head_conditioning):
        super().__init__(reference)
        self.head_conditioning = head_conditioning
        self.bias_size = self.num_decoder_layers * self.config.d_model
        if head_conditioning:
            dim = self.config.d_model
            old = self.conditioner[-1]
            self.conditioner[-1] = nn.Linear(
                dim, self.bias_size + 2 * dim + _ConditionedLMHead.rank,
                device=old.weight.device, dtype=old.weight.dtype,
            )
            nn.init.zeros_(self.conditioner[-1].weight)
            nn.init.zeros_(self.conditioner[-1].bias)
            self.model.lm_head = _ConditionedLMHead(self.model.lm_head, self._owner)

    def conditioning_parameters(self):
        yield from super().conditioning_parameters()
        if self.head_conditioning:
            yield from self.model.lm_head.down.parameters()
            yield from self.model.lm_head.up.parameters()

    @contextmanager
    def decoder_condition(self, omega):
        if not self.head_conditioning:
            with super().decoder_condition(omega):
                yield
            return
        weight = self.conditioner[0].weight
        w = torch.as_tensor(omega, device=weight.device, dtype=weight.dtype)
        if w.ndim > 1 or not w.numel() or not ((w >= 0) & (w <= 1)).all():
            raise ValueError("omega must contain finite values in [0,1]")
        w = w.reshape(-1)
        state = self.conditioner(torch.stack((w, 1-w), dim=-1))
        dim = self.config.d_model
        bias, gamma, beta, raw_gate = state.split([self.bias_size, dim, dim, _ConditionedLMHead.rank], dim=-1)
        # Nonzero preference-dependent gate makes the zero up-projection learn on step 1.
        gate = (1 - w[:, None]) * (1 + raw_gate.tanh())
        token = _active_condition.set((self._owner, bias.reshape(len(w), self.num_decoder_layers, dim),
                                       (gamma, beta, gate)))
        try:
            yield
        finally:
            _active_condition.reset(token)

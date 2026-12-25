"""Preference conditioning for TIGER. Defaults reproduce the original RT pilot."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from scripts.beauty_conditional.evaluate import Evaluator, OMEGAS, decode

# A scope belongs to one model and is restored even if decoding fails. No condition
# is stored on the TIGER encoder, a batch or a persistent decoder cache.
_active_condition = ContextVar("rt_tiger_decoder_condition", default=None)
ENCODINGS = ("raw", "thermometer")
FILM = ("decoder_film", "output_film")
HYPER_RANK = 8
INJECTIONS = ("decoder_additive", "output_concat", "encoder_token", "decoder_token", *FILM, "hypernetwork")
THRESHOLDS = 16


def preference_features(w, encoding):
    if encoding == "raw":
        return torch.stack((w, 1 - w), dim=-1)
    if encoding == "thermometer":
        # Midpoints give both endpoints nonzero probability under Uniform(0,1).
        edges = (torch.arange(THRESHOLDS, device=w.device) + .5) / THRESHOLDS
        return (w[:, None] >= edges).to(w.dtype)
    raise ValueError(f"Unknown preference encoding: {encoding}")


def _condition_users(owner, rows, level=0):
    active = _active_condition.get()
    if active is None or active[0] is not owner:
        raise RuntimeError("RT decoder requires a model.decoder_condition(omega) scope")
    values = active[1][:, level]
    users = len(values)
    if rows % users:
        raise ValueError(f"{rows} rows cannot be grouped by {users} omega values")
    return values


def _condition_rows(owner, rows, level=0):
    values = _condition_users(owner, rows, level)
    users = len(values)
    # Candidates and beam groups are contiguous per user.
    if users == 1:
        return values.expand(rows, -1)
    return values if users == rows else values.repeat_interleave(rows // users, dim=0)


class _ConditionedBlock(nn.Module):
    def __init__(self, block, owner, level, film=False):
        super().__init__()
        self.film = film
        self.block = block
        self.owner = owner
        self.level = level

    def forward(self, hidden_states, *args, **kwargs):
        bias = _condition_rows(self.owner, len(hidden_states), self.level)
        bias = bias.to(hidden_states.dtype).unsqueeze(1)
        if self.film:
            scale, bias = bias.chunk(2, dim=-1)
            hidden_states = hidden_states * (1 + scale)
        hidden_states = hidden_states + bias
        return self.block(hidden_states, *args, **kwargs)


class _HyperHead(nn.Module):
    """Generate a rank-8 weight update and bias per preference, shared across beams."""
    def __init__(self, head, owner):
        super().__init__()
        self.head = head
        self.owner = owner

    def forward(self, states):
        logits = self.head(states)
        params = _condition_users(self.owner, len(states)).to(logits.dtype)
        n, d, v = len(params), states.size(-1), logits.size(-1)
        a, b, bias = params.split([d * HYPER_RANK, HYPER_RANK * v, v], dim=-1)
        h = states.to(logits.dtype).reshape(n, -1, d)
        delta = (h @ a.reshape(n, d, HYPER_RANK)) @ b.reshape(n, HYPER_RANK, v)
        return logits + (delta + bias[:, None]).reshape_as(logits)


class _ConcatHead(nn.Module):
    """Linear [W B] @ [h; e(w)] without tiling the preference across positions."""
    def __init__(self, head, owner):
        super().__init__()
        self.head = head
        self.owner = owner

    def forward(self, states):
        logits = self.head(states)
        return logits + _condition_rows(self.owner, len(states))[:, None].to(logits.dtype)


class _PromptDecoder(nn.Module):
    """Insert a soft token before each BOS and remove its output before scoring."""
    def __init__(self, decoder, owner):
        super().__init__()
        self.decoder = decoder
        self.owner = owner

    def forward(self, input_ids, attention_mask=None, inputs_embeds=None, beam_pack=1, **kwargs):
        if inputs_embeds is not None or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise ValueError("Decoder prompt requires complete uncached TIGER prefixes")
        n = len(input_ids)
        embedded = self.decoder.embed_tokens(input_ids).unflatten(1, (beam_pack, -1))
        token = _condition_rows(self.owner, n)[:, None, None].expand(-1, beam_pack, 1, -1)
        embedded = torch.cat((token.to(embedded.dtype), embedded), dim=2).flatten(1, 2)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = nn.functional.pad(attention_mask, (1, 0), value=1)
        output = self.decoder(inputs_embeds=embedded, attention_mask=attention_mask, **kwargs)
        states = output.last_hidden_state.unflatten(1, (beam_pack, -1))
        output.last_hidden_state = states[:, :, 1:].flatten(1, 2)
        return output


class RTConditionalTiger(nn.Module):
    """A trainable TIGER copy with a single selected preference input."""

    injection = "decoder_additive"

    def __init__(self, base, *, injection="decoder_additive", encoding="raw"):
        super().__init__()
        if injection not in INJECTIONS or encoding not in ENCODINGS:
            raise ValueError(f"Unknown preference configuration: {injection}, {encoding}")
        self.injection, self.encoding = injection, encoding
        self.base = copy.deepcopy(base).requires_grad_(True)
        blocks = self.base.model.decoder.block
        self._owner = object()
        self.num_decoder_layers = len(blocks)
        dim = self.config.d_model
        weight = self.base.model.shared.weight
        output_dim = dim
        if injection in ("decoder_additive", "decoder_film"):
            film = injection == "decoder_film"
            output_dim = self.num_decoder_layers * dim * (2 if film else 1)
            for level, block in enumerate(blocks):
                blocks[level] = _ConditionedBlock(block, self._owner, level, film=film)
        elif injection == "output_film":
            output_dim = 2 * dim
            self.model.lm_head = _ConditionedBlock(self.model.lm_head, self._owner, 0, film=True)
        elif injection == "hypernetwork":
            vocab = self.model.lm_head.out_features
            output_dim = HYPER_RANK * (dim + vocab) + vocab
            self.model.lm_head = _HyperHead(self.model.lm_head, self._owner)
        elif injection == "output_concat":
            output_dim = self.model.lm_head.out_features
            self.model.lm_head = _ConcatHead(self.model.lm_head, self._owner)
        elif injection == "decoder_token":
            self.model.decoder = _PromptDecoder(self.model.decoder, self._owner)
        self.conditioner = nn.Sequential(
            nn.Linear(2 if encoding == "raw" else THRESHOLDS, dim),
            nn.Tanh(),
            nn.Linear(dim, output_dim),
        ).to(device=weight.device, dtype=weight.dtype)
        # Keep A random so B receives gradients on step one. B and bias start at zero.
        start = HYPER_RANK * dim if injection == "hypernetwork" else 0
        nn.init.zeros_(self.conditioner[-1].weight[start:])
        nn.init.zeros_(self.conditioner[-1].bias)
        if injection in ("encoder_token", "decoder_token"):
            # A real token is not attention-neutral. Start independent of w at SFT scale.
            with torch.no_grad():
                self.conditioner[-1].bias.copy_(weight[self.decoder_start_token_id])

    @property
    def model(self):
        return self.base.model

    @property
    def config(self):
        return self.base.config

    @property
    def decoder_start_token_id(self):
        return self.base.decoder_start_token_id

    @property
    def item_semantic_ids(self):
        return self.base.item_semantic_ids

    def conditioning_parameters(self):
        return self.conditioner.parameters()

    @contextmanager
    def decoder_condition(self, omega):
        """Activate one shared ω or one per history for the enclosed decoder calls."""
        weight = self.conditioner[0].weight
        w = torch.as_tensor(omega, device=weight.device, dtype=weight.dtype)
        if w.ndim > 1 or w.numel() == 0:
            raise ValueError("omega must be a scalar or a nonempty vector of per-user weights")
        w = w.reshape(-1)
        if not ((w >= 0) & (w <= 1)).all():
            raise ValueError("omega must be finite and in [0,1]")
        features = preference_features(w, self.encoding)
        levels = self.num_decoder_layers if self.injection in ("decoder_additive", "decoder_film") else 1
        deltas = self.conditioner(features).view(len(w), levels, -1)
        token = _active_condition.set((self._owner, deltas))
        try:
            yield
        finally:
            _active_condition.reset(token)

    def _batch_condition(self, batch):
        w = batch["omega"]
        if torch.as_tensor(w).numel() not in (1, len(batch["user_ids"])):
            raise ValueError("omega must supply one weight per history or one shared weight")
        return self.decoder_condition(w)

    def _prepare(self, batch):
        if self.injection != "encoder_token":
            return batch
        if "_tiger_encoder_last_hidden_state" in batch:
            raise ValueError("Encoder token requires a fresh history for the current omega")
        prefix = _condition_rows(self._owner, len(batch["user_ids"]))[:, None]
        return dict(batch, _tiger_encoder_prefix=prefix)

    def _history_encoder_outputs(self, batch):
        return self.base._history_encoder_outputs(self._prepare(batch))

    def encoded_batch(self, batch):
        if self.injection == "encoder_token":
            # Never reuse a history computed for a different preference.
            return batch
        return self.base.cache_history_encoding(batch)

    def forward(self, batch):
        with self._batch_condition(batch):
            return self.base(self._prepare(batch))

    def candidate_token_logits(self, batch, *, candidate_token_ids, candidate_token_mask=None):
        with self._batch_condition(batch):
            return self.base.candidate_token_logits(
                self._prepare(batch),
                candidate_token_ids=candidate_token_ids,
                candidate_token_mask=candidate_token_mask,
            )

    @torch.inference_mode()
    def decode(self, batch, trie, **kwargs):
        with self._batch_condition(batch):
            return decode(self, batch, trie, **kwargs)

    @torch.inference_mode()
    def generate(self, batch, **kwargs):
        with self._batch_condition(batch):
            return self.base.generate(self._prepare(batch), **kwargs)


@torch.inference_mode()
def evaluate_grid(
    inputs,
    model,
    loader,
    *,
    run,
    split,
    checkpoint,
    output_dir,
    omegas=OMEGAS,
    decoders=("beam", "sample"),
    seed=42,
    normalized=True,
    metrics_only=False,
    num_beams=10,
    num_return_sequences=10,
):
    """Run the standard single-pass evaluator with the appropriate condition at each point."""
    evaluator = Evaluator(
        inputs, model, loader, run, split, checkpoint, output_dir, seed, normalized=normalized,
        num_beams=num_beams, num_return_sequences=num_return_sequences
    )
    was_training = model.training
    model.eval()
    rows = []
    try:
        for omega in omegas:
            with model.decoder_condition(float(omega)):
                rows.extend(evaluator.point(decoder, omega=omega, metrics_only=metrics_only)
                            for decoder in decoders)
        return rows
    finally:
        model.train(was_training)

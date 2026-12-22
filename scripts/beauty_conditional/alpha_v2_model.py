"""Beauty alpha v2: gated decoder conditioning and an eligible-child policy."""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch

from scripts.beauty_conditional.alpha_model import AlphaConditionalTiger, evaluate_alpha_grid
from scripts.beauty_conditional.evaluate import decode
from scripts.beauty_conditional.rt21_losses import valid_logp
from scripts.beauty_conditional.rt_model import RTConditionalTiger, _active_condition
from scripts.beauty_conditional.train import EligibleTrie, unique_history

EVAL_ALPHAS = (0, 0.5, 1, 2, 3, 4, 8)


class AlphaV2Tiger(RTConditionalTiger):
    """Fully trainable SFT backbone with alpha-gated per-layer decoder biases."""

    def __init__(self, base, tokens):
        super().__init__(base)
        self.register_buffer("catalog_tokens", tokens.detach().clone(), persistent=False)
        self._trie = None

    @property
    def trie(self):
        device = self.model.shared.weight.device
        if self._trie is None or self._trie.tokens.device != device:
            self._trie = EligibleTrie(self.catalog_tokens, device)
        return self._trie

    @contextmanager
    def decoder_condition(self, alpha):
        weight = self.conditioner[0].weight
        a = torch.as_tensor(alpha, device=weight.device, dtype=torch.float32)
        if a.ndim > 1 or a.numel() == 0 or not ((a >= 0) & (a <= 8)).all():
            raise ValueError("alpha must be a scalar or vector of finite values in [0,8]")
        a = a.reshape(-1)
        u = a.log1p() / math.log(9)
        features = torch.stack((u, 1 - u), dim=-1).to(weight.dtype)
        bias = self.conditioner(features).reshape(len(a), self.num_decoder_layers, -1)
        bias = bias * (a / 8).to(bias.dtype)[:, None, None]
        token = _active_condition.set((self._owner, bias))
        try:
            yield
        finally:
            _active_condition.reset(token)

    _batch_condition = AlphaConditionalTiger._batch_condition

    def optimizer_groups(self):
        return [
            {"params": self.base.parameters(), "lr": 3e-5},
            {"params": self.conditioner.parameters(), "lr": 3e-4},
        ]

    def eligible_log_probs(self, batch, items):
        """Sum eligible-child log-probabilities over each proposed unseen item's SID."""
        history = unique_history(batch)
        if items.ndim != 2 or items.shape[0] != len(history) or items.dtype != torch.long:
            raise ValueError("items must contain long internal item IDs shaped [B,K]")
        if (items < 1).any() or (items > self.trie.n).any() or (items[:, :, None] == history[:, None]).any():
            raise ValueError("Candidates must be eligible catalog items outside observed history")
        with self._batch_condition(batch):
            return valid_logp(self.base, batch, self.trie, history, items)

    @torch.inference_mode()
    def decode(self, batch, *, decoder, k=10, temperature=1.0, generator=None):
        with self._batch_condition(batch):
            return decode(self, batch, self.trie, decoder=decoder, k=k, temperature=temperature,
                          generator=generator, normalized=True)

    @torch.inference_mode()
    def generate(self, batch, *, num_beams=None, num_return_sequences=None,
                 do_sample=False, temperature=1.0, generator=None):
        """Generate semantic IDs under the same eligible-child law as candidate scoring."""
        count = self.base._num_return_sequences if num_return_sequences is None else num_return_sequences
        width = count if do_sample else max(num_beams or self.base._num_beams, count)
        ids, _ = self.decode(batch, decoder="sample" if do_sample else "beam", k=width,
                             temperature=temperature, generator=generator)
        return self.trie.tokens[ids[:, :count]]


def evaluate_alpha_v2_grid(inputs, model, loader, *, run, split, checkpoint, output_dir,
                           alphas=EVAL_ALPHAS, decoders=("beam", "sample"), seed=42):
    """Export fixed-alpha points for this checkpoint with eligible renormalization."""
    return evaluate_alpha_grid(inputs, model, loader, run=run, split=split, checkpoint=checkpoint,
                               output_dir=output_dir, alphas=alphas, decoders=decoders, seed=seed,
                               normalized=True)

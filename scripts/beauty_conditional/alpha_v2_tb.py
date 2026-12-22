"""Beauty v2: alpha-decayed SFT and history-eligible TB with one reward anchor."""
from __future__ import annotations

import math

import torch

from scripts.beauty_conditional.alpha_cache import ALPHAS
from scripts.beauty_conditional.alpha_tb import AlphaTBOutput
from scripts.beauty_conditional.train import weighted_sft


def alpha_tb_step(model, batch, cache, sampler, *, step, tb_weight, alpha=None, generator=None):
    """Use the same per-row alpha for both losses, the reward anchor, and the exact Z."""
    if tb_weight is not None and (not math.isfinite(tb_weight) or tb_weight < 0):
        raise ValueError("tb_weight must be nonnegative and finite")
    target = batch["target_token_ids"]
    size = target.shape[0]
    grid = torch.tensor(ALPHAS, device=target.device, dtype=torch.float32)
    if alpha is None:
        alpha = grid[torch.randint(len(grid), (size,), device=target.device, generator=generator)]
    else:
        alpha = torch.as_tensor(alpha, device=target.device, dtype=grid.dtype)
        if alpha.ndim == 0:
            alpha = alpha.expand(size)
        if alpha.shape != (size,) or not torch.isin(alpha, grid).all():
            raise ValueError("Expected one cached alpha per example")

    batch = dict(batch, alpha=alpha)
    out = model(batch)
    sft = weighted_sft(out.logits, target, batch["target_token_mask"], (1 + alpha).reciprocal())
    rows = batch["example_indices"]
    with torch.no_grad():
        candidates = sampler.sample(batch, model=model, generator=generator, step=step)
        sampled_ids = candidates.extra["candidate_item_ids"]
        if sampled_ids.shape != (size, 4) or not torch.equal(sampled_ids[:, 0], batch["target_item_ids"]):
            raise ValueError("Expected the observed positive followed by three curriculum negatives")
        kept = sampled_ids[:, :3]
        anchor = cache.best_negative(rows, alpha, kept)
        items = torch.cat((kept, anchor[:, None]), dim=1)
        log_r, log_z = cache.lookup(rows, items, alpha)
        if not torch.isfinite(log_r).all() or not torch.isfinite(log_z).all():
            raise ValueError("TB candidate or normalizer is outside the eligible reward support")
    scoring_batch = dict(batch, _tiger_encoder_last_hidden_state=out.extra["encoder_last_hidden_state"],
                         _tiger_encoder_attention_mask=out.extra["encoder_attention_mask"])
    log_p = model.eligible_log_probs(scoring_batch, items)
    tb = (log_z[:, None] + log_p - log_r).square().mean()
    total = None if tb_weight is None else sft + tb_weight * tb
    return AlphaTBOutput(total, sft, tb, alpha, items)

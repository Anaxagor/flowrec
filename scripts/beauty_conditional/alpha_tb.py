"""Full SFT and fixed-normalizer trajectory balance for the Beauty alpha experiment."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from scripts.beauty_conditional.alpha_cache import ALPHAS
from scripts.run_tiger import item_id_to_semantic_row, restrict_item_id_mapping_to_scorer_vocab


def build_sampler(inputs, *, curriculum_steps=640, num_negatives=3):
    # This experiment used a random pool and an abrupt easy/hard switch.
    # Keep that exact sampler local, without altering flowrec.candidates.
    from scripts.beauty_conditional.legacy import item_model as source

    mapping = restrict_item_id_mapping_to_scorer_vocab(item_id_to_semantic_row(inputs.dm), inputs.teacher)
    return source.ItemModelSemanticIDCandidateSampler(
        inputs.teacher, item_semantic_ids=inputs.model.item_semantic_ids.detach().cpu(),
        item_id_to_semantic_row=mapping, cfg=source.ItemModelSemanticCandidateConfig(
            num_negative_samples=num_negatives, include_positive=True, easy_negative_steps=curriculum_steps,
            num_random_negatives=0, candidate_sampling_temperature=1., candidate_pool_size=1024,
            score_chunk_size=50000, pool_strategy="random_pool",
        ),
    )


@dataclass
class AlphaTBOutput:
    loss: torch.Tensor | None
    sft_loss: torch.Tensor
    tb_loss: torch.Tensor
    alpha: torch.Tensor
    candidate_item_ids: torch.Tensor


def alpha_tb_step(model, batch, cache, sampler, *, step, tb_weight, alpha=None, generator=None):
    """Pass None for tb_weight to return unweighted components for gradient calibration."""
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
    # TIGER's production SFT is token CE over the entire vocabulary.
    labels = target.masked_fill(~batch["target_token_mask"].bool(), -100)
    sft = F.cross_entropy(out.logits.transpose(1, 2), labels)
    with torch.no_grad():
        candidates = sampler.sample(batch, model=model, generator=generator, step=step)
        items = candidates.extra["candidate_item_ids"]
        log_reward, log_z = cache.lookup(batch["example_indices"], items, alpha)
    scoring_batch = dict(batch, _tiger_encoder_last_hidden_state=out.extra["encoder_last_hidden_state"],
                         _tiger_encoder_attention_mask=out.extra["encoder_attention_mask"])
    log_p = model.candidate_log_probs(
        scoring_batch, candidate_token_ids=candidates.candidate_token_ids,
        candidate_token_mask=candidates.candidate_token_mask,
    )
    # Stay in log space. A post-composition reward floor would change the target
    # without changing its cached normalizer, particularly at high alpha.
    tb = (log_z[:, None] + log_p - log_reward).square().mean()
    total = None if tb_weight is None else sft + tb_weight * tb
    return AlphaTBOutput(total, sft, tb, alpha, items)

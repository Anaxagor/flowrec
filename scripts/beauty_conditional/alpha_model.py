"""Full TIGER fine-tuning with a per-history reward exponent on the decoder."""

from __future__ import annotations

import torch

from scripts.beauty_conditional.evaluate import Evaluator
from scripts.beauty_conditional.rt_model import RTConditionalTiger


class AlphaConditionalTiger(RTConditionalTiger):
    """Wrap the ordinary SFT TIGER from load_inputs(config).model."""

    def decoder_condition(self, alpha):
        """Map [0,8] onto the RT conditioner's two existing input features."""
        alpha = torch.as_tensor(alpha, device=self.conditioner[0].weight.device)
        if alpha.ndim > 1 or alpha.numel() == 0 or not ((alpha >= 0) & (alpha <= 8)).all():
            raise ValueError("alpha must be a scalar or nonempty vector of finite values in [0,8]")
        return super().decoder_condition(alpha / 8)

    def _batch_condition(self, batch):
        alpha = batch["alpha"]
        if torch.as_tensor(alpha).numel() not in (1, len(batch["user_ids"])):
            raise ValueError("alpha must supply one value per history or one shared value")
        return self.decoder_condition(alpha)

    def candidate_log_probs(self, batch, *, candidate_token_ids, candidate_token_mask=None):
        """Sum production catalog-normalized token log-probabilities along each SID."""
        with self._batch_condition(batch):
            return self.base.score_items_valid_actions(
                batch,
                candidate_token_ids=candidate_token_ids,
                candidate_token_mask=candidate_token_mask,
            )


@torch.inference_mode()
def evaluate_alpha_grid(inputs, model, loader, *, run, split, checkpoint, output_dir,
                        alphas=(0, 1, 2, 4, 8), decoders=("beam", "sample"), seed=42, normalized=False):
    """Export one evaluation point per decoder and fixed inference alpha."""
    evaluator = Evaluator(inputs, model, loader, run, split, checkpoint, output_dir, seed,
                          normalized=normalized)
    was_training = model.training
    model.eval()
    rows = []
    try:
        for alpha in alphas:
            with model.decoder_condition(float(alpha)):
                rows.extend(evaluator.point(decoder, alpha=float(alpha)) for decoder in decoders)
        return rows
    finally:
        model.train(was_training)

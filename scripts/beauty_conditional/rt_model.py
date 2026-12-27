"""Compatibility imports and Beauty-specific validation."""
import torch

from flowrec.ft_methods.mogfn.conditioning import (
    RTConditionalTiger, ENCODINGS, FILM, INJECTIONS, THRESHOLDS, HYPER_RANK,
    preference_features, _active_condition, _condition_rows, _condition_users,
    _ConditionedBlock, _ConcatHead, _HyperHead, _PromptDecoder,
)
from scripts.beauty_conditional.evaluate import Evaluator, OMEGAS, decode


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

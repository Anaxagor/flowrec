"""Reproduce the local Beauty alpha-conditioned SFT+TB calibration and one CPU smoke step."""
import argparse
import json
import math
import os
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.ft_methods.calibration import calibrate_from_loss_pairs
from scripts.beauty_conditional.alpha_cache import ALPHAS, AlphaCache
from scripts.beauty_conditional.alpha_model import AlphaConditionalTiger
from scripts.beauty_conditional.alpha_tb import alpha_tb_step, build_sampler
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json
from scripts.beauty_conditional.train import _indices


def preflight(source, folder, output, rho, seed):
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("Expected a finite positive gradient ratio")
    torch.manual_seed(seed)
    inputs = load_inputs(read_json(source))
    cache = AlphaCache(folder, input_manifest_sha256=inputs.manifest_sha256)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    if len(dataset) != cache.manifest["train_examples"]:
        raise ValueError("Training set and reward cache have different sizes")
    model = AlphaConditionalTiger(inputs.model).train()
    params = list(model.parameters())
    sampler = build_sampler(inputs, curriculum_steps=640, num_negatives=3)
    rng = torch.Generator().manual_seed(seed)
    counts = {a: 0 for a in ALPHAS}
    indices = _indices(len(dataset), 32, 6, seed)
    def probe_pairs():
        for ids in indices[:5]:
            out = alpha_tb_step(model, collate(ids.tolist()), cache, sampler,
                                step=0, tb_weight=None, generator=rng)
            for a in out.alpha.tolist():
                counts[a] += 1
            yield out.sft_loss, out.tb_loss

    calibration = calibrate_from_loss_pairs(probe_pairs(), params, target_ratio=rho)
    if not all(counts.values()):
        raise RuntimeError("Probe missed a requested alpha")
    weight = calibration["weight"]
    out = alpha_tb_step(model, collate(indices[-1].tolist()), cache, sampler,
                        step=640, tb_weight=weight, generator=rng)
    out.loss.backward()
    for name, parameters in (("TIGER", model.base.parameters()), ("alpha MLP", model.conditioner.parameters())):
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients or not all(g.isfinite().all() for g in gradients) or not any(g.count_nonzero() for g in gradients):
            raise RuntimeError(f"Invalid {name} gradients")
    # All updates live only in this smoke process. Never overwrite the source SFT checkpoint.
    optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=.01)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
    optimizer.step()
    if not all(p.isfinite().all() for p in params):
        raise RuntimeError("Non-finite parameter after smoke update")
    receipt = dict(dataset="Beauty 2014 LOO", seed=seed, device="cpu", smoke=True,
                   source_config=str(source), init_sha256=read_json(source)["input_sha256"]["tiger_checkpoint"],
                   input_manifest_sha256=inputs.manifest_sha256, cache_manifest_sha256=sha256_file(folder / "manifest.json"),
                   base_family=cache.manifest["base_family"], alphas=ALPHAS, train_rows=len(dataset),
                   row_indices=[ids.tolist() for ids in indices], alpha_counts_calibration=counts,
                   trainable_parameters=sum(p.numel() for p in params if p.requires_grad),
                   rho=rho, calibration_result=calibration, tb_weight=weight, sft_weight=1,
                   calibration="median per-batch auxiliary/reference L2 gradient ratio; 5 batches of 32; sampler step 0",
                   smoke_sampler_step=640, smoke_alpha=out.alpha.tolist(), smoke_candidates=list(out.candidate_item_ids.shape),
                   sft_loss=out.sft_loss.item(), tb_loss=out.tb_loss.item(),
                   total_loss=out.loss.item(), pre_clip_grad_norm=grad_norm.item())
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(f"{output}: lambda={weight:.8g}, SFT={out.sft_loss.item():.4f}, TB={out.tb_loss.item():.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "artifacts/beauty_conditional_20261203/inputs.local.json")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rho", type=float, default=.25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    preflight(args.source, args.cache, args.output, args.rho, args.seed)

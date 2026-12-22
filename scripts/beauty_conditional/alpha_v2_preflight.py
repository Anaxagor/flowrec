"""Local mixed-alpha gradient calibration and isolated CPU steps for the three v2 controls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from flowrec.ft_methods.calibration import calibrate_from_loss_pairs
from scripts.beauty_conditional.alpha_cache import ALPHAS
from scripts.beauty_conditional.alpha_tb import build_sampler
from scripts.beauty_conditional.alpha_v2_cache import V2AlphaCache
from scripts.beauty_conditional.alpha_v2_model import AlphaV2Tiger
from scripts.beauty_conditional.alpha_v2_tb import alpha_tb_step
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json
from scripts.beauty_conditional.train import _indices, unique_history


def run_smoke(model, batch, cache, sampler, seed, weight, alpha):
    params = list(model.parameters())
    out = alpha_tb_step(model, batch, cache, sampler, step=640, tb_weight=weight,
                        alpha=alpha, generator=torch.Generator().manual_seed(seed))
    ids = out.candidate_item_ids
    seen = (ids[:, :, None] == unique_history(batch)[:, None, :]).any()
    duplicates = ids.sort(dim=1).values.diff(dim=1).eq(0).any()
    if seen or duplicates or not torch.equal(ids[:, 0], batch["target_item_ids"]):
        raise RuntimeError("Smoke candidates contain history, duplicates or an incorrect positive")
    out.loss.backward()
    gradients = {}
    for key, group in (("tiger", model.base), ("conditioner", model.conditioner)):
        norms = [p.grad.detach().norm().double() for p in group.parameters() if p.grad is not None]
        norm = torch.stack(norms).norm()
        expect_zero = key == "conditioner" and alpha == 0
        if not norm.isfinite() or ((norm == 0).item() != expect_zero):
            raise RuntimeError(f"Unexpected {key} gradient norm {norm}")
        gradients[key] = norm.item()
    before = model.base.model.shared.weight.detach().clone()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=.01)
    learning_rates = {name: group["lr"] for name, group in zip(("backbone", "conditioner"), optimizer.param_groups)}
    optimizer.step()
    delta = (model.base.model.shared.weight.detach() - before).norm().item()
    if not all(p.isfinite().all() for p in params) or not delta > 0:
        raise RuntimeError("CPU optimizer step did not produce a finite TIGER update")
    return dict(tb_weight=weight, learning_rates=learning_rates, alpha=out.alpha.tolist(), candidate_item_ids=ids.tolist(),
                candidates_in_history=0, duplicate_candidates=0, sft_loss=out.sft_loss.item(),
                tb_loss=out.tb_loss.item(), total_loss=out.loss.item(), grad_norms=gradients,
                pre_clip_grad_norm=grad_norm.item(), shared_embedding_update_norm=delta)


def preflight(source, folder, output, seed, *, inputs=None):
    if inputs is None:
        inputs = load_inputs(read_json(source))
    cache = V2AlphaCache(folder, input_manifest_sha256=inputs.manifest_sha256)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    if len(dataset) != cache.manifest["train_examples"]:
        raise ValueError("Cache and reconstructed train data sizes differ")
    sampler = build_sampler(inputs)
    indices = _indices(len(dataset), 32, 6, seed)
    counts = dict.fromkeys(ALPHAS, 0)
    # Reset before construction so every arm starts with the same base and conditioner.
    def fresh_model():
        torch.manual_seed(seed)
        return AlphaV2Tiger(inputs.model, inputs.tokens).train()

    model = fresh_model()
    generator = torch.Generator().manual_seed(seed)
    def loss_pairs():
        for rows in indices[:5]:
            out = alpha_tb_step(model, collate(rows.tolist()), cache, sampler,
                                step=0, tb_weight=None, generator=generator)
            for a in out.alpha.tolist():
                counts[a] += 1
            yield out.sft_loss, out.tb_loss

    calibration = calibrate_from_loss_pairs(loss_pairs(), list(model.parameters()), target_ratio=1.)
    del model
    if not all(counts.values()):
        raise RuntimeError("Mixed calibration missed an alpha")
    weight = calibration["weight"]
    batch = collate(indices[5].tolist())
    smokes = {name: run_smoke(fresh_model(), batch, cache, sampler, seed + 1, weight, alpha)
              for name, alpha in (("conditional", None), ("fixed0", 0), ("fixed8", 8))}
    receipt = dict(dataset="Beauty 2014 LOO", version=2, base_family=cache.manifest["base_family"],
                   source_config=str(source), input_manifest_sha256=inputs.manifest_sha256,
                   init_sha256=read_json(source)["input_sha256"]["tiger_checkpoint"],
                   cache_manifest_sha256=sha256_file(folder / "manifest.json"),
                   train_rows=len(dataset), device="cpu", seed=seed, alphas=ALPHAS, rho=1,
                   sft_weight="1/(1+alpha)", tb_weight=weight, calibration_result=calibration,
                   calibration_step=0, calibration_alpha_counts=counts,
                   calibration_examples=[rows.tolist() for rows in indices[:5]],
                   smoke_sampler_step=640, smoke_examples=indices[5].tolist(), smokes=smokes)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(f"{output}: lambda={weight:.8g}, 3 CPU optimizer steps passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/beauty_conditional_20261203/inputs.local.json")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    preflight(args.source, args.cache, args.output, args.seed)

"""One fixed-budget Beauty v2 run. Reuse an arm's calibrated weight across its three runs."""
import argparse
import json
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.alpha_tb import build_sampler
from scripts.beauty_conditional.alpha_v2_cache import V2AlphaCache
from scripts.beauty_conditional.alpha_v2_model import AlphaV2Tiger, EVAL_ALPHAS, evaluate_alpha_v2_grid
from scripts.beauty_conditional.alpha_v2_tb import alpha_tb_step
from scripts.beauty_conditional.inputs import ROOT, load_inputs, read_json
from scripts.beauty_conditional.train import _indices, _move


def train(arm, mode, steps, output, source, cache_root, device, cache_loader=None):
    if steps < 1:
        raise ValueError("Positive optimizer step budget required")
    seed = 42
    torch.manual_seed(seed)
    inputs = load_inputs(read_json(source))
    folder = cache_root / arm
    receipt = read_json(cache_root / f"preflight_{arm}.json")
    cache = (cache_loader or V2AlphaCache)(folder, input_manifest_sha256=inputs.manifest_sha256,
                         base_family={"A": "sasrec", "B": "historical"}[arm])
    if (receipt["cache_manifest_sha256"] != sha256_file(folder / "manifest.json")
            or receipt["input_manifest_sha256"] != inputs.manifest_sha256 or receipt["rho"] != 1
            or receipt["init_sha256"] != read_json(source)["input_sha256"]["tiger_checkpoint"]):
        raise ValueError("Preflight provenance differs from current run")
    for filename, digest in cache.manifest["output_sha256"].items():
        if cache_loader is not None and filename == "base_reward.npy":
            continue  # The staged reader verifies the source hash and authenticates each slice.
        if sha256_file(folder / filename) != digest:
            raise ValueError(f"Reward cache checksum mismatch: {filename}")
    fixed = {"conditional": None, "fixed0": 0, "fixed8": 8}[mode]
    tag = f"{arm}_{mode}"
    dest = output / tag
    dest.mkdir(parents=True, exist_ok=False)
    model = AlphaV2Tiger(inputs.model, inputs.tokens).to(device).train()
    inputs.teacher.to(device)
    sampler = build_sampler(inputs)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=.01)
    ds, collate = create_indexed_parts(inputs.dm, None)
    rng = torch.Generator(device=device).manual_seed(seed)
    config = dict(arm=arm, mode=mode, seed=seed, steps=steps, batch_size=32, tb_weight=receipt["tb_weight"],
                  preflight_sha256=sha256_file(cache_root / f"preflight_{arm}.json"), device=str(device),
                  selection="final predeclared step", learning_rates=[g["lr"] for g in optimizer.param_groups])
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (dest / "steps.jsonl").open("x", buffering=1) as log:
        for step, indices in enumerate(_indices(len(ds), 32, steps, seed), 1):
            batch = _move(collate(indices.tolist()), device)
            optimizer.zero_grad(set_to_none=True)
            out = alpha_tb_step(model, batch, cache, sampler, step=step-1, tb_weight=receipt["tb_weight"],
                                alpha=fixed, generator=rng)
            out.loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == steps:
                log.write(json.dumps(dict(step=step, sft=out.sft_loss.item(), tb=out.tb_loss.item(),
                                          loss=out.loss.item(), grad_norm=grad.item()), allow_nan=False) + "\n")
            if step % 500 == 0 or step == steps:
                tmp = dest / "last.tmp"
                torch.save(dict(model=model.state_dict(), step=step, config=config), tmp)
                tmp.replace(dest / "last.pt")
    checkpoint = dest / "last.pt"
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device)["model"])
    for split, loader in (("validation", inputs.dm.val_dataloader()), ("test", inputs.dm.test_dataloader())):
        rows = evaluate_alpha_v2_grid(inputs, model, loader, run=tag, split=split, checkpoint=checkpoint,
                                      output_dir=dest / "evaluation", alphas=EVAL_ALPHAS if fixed is None else (fixed,))
        if any(row["users"] != 22363 for row in rows):
            raise ValueError("Incomplete evaluation population")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("A", "B"), required=True)
    p.add_argument("--mode", choices=("conditional", "fixed0", "fixed8"), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT / "artifacts/beauty_conditional_20261203/inputs.local.json")
    p.add_argument("--cache-root", type=Path, default=ROOT / "artifacts/beauty_alpha_tb_v2")
    p.add_argument("--device", default="cuda")
    train(**vars(p.parse_args()))

"""Beauty LOO reference-tilted pilot. Compare two predeclared runs with identical splits."""
import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import ALPHAS, OMEGAS, evaluate_frozen
from scripts.beauty_conditional.inputs import load_inputs
from scripts.beauty_conditional.pilot import read, validation_slice
from scripts.beauty_conditional.rt_losses import load_shortlist, rt_loss
from scripts.beauty_conditional.rt_model import RTConditionalTiger, evaluate_grid
from scripts.beauty_conditional.train import EligibleTrie, _indices, _move, _sync, _write, selection

METHODS = ("rt_vargrad", "rt_grpo")
SEED = 43


def atomic_checkpoint(path, model, step, method):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), step=step, method=method, seed=SEED), temporary)
    temporary.replace(path)


def train(inputs, shortlist, provenance, method, root, smoke, device, *, normalized=False,
          balanced=False, batch_size=32):
    dest = root / ("gpu_smoke" if smoke else "training") / method
    dest.mkdir(parents=True, exist_ok=False)
    steps = (1 if balanced else 20) if smoke else 8000
    interval = steps if smoke else 4000
    objective = rt_loss
    reference = "frozen full-vocabulary SID log probability"
    reward = "8*w*log(S)+8*(1-w)*log(V)"
    anchor = "eligible novelty max"
    if normalized:
        from scripts.beauty_conditional.rt21_losses import rt21_loss
        objective = rt21_loss
        reference = "frozen eligible-child-normalized SID log probability"
        reward = "8*(1-w)*log(V)"
        anchor = "eligible argmax S*V"
    if balanced:
        from scripts.beauty_conditional.rt_balanced import AdaptiveTiger, balanced_loss, sample_preferences
        reward = "8*(1-w)*log(0.05+0.95*train_novelty_minmax)"
    _write(dest / "config.json", dict(method=method, seed=SEED, split="beauty2014_leave_one_out",
           train_steps=steps, batch_size=batch_size, group_size=8, conditioning_lr=3e-4, base_lr=5e-5,
           grad_clip=0.5, adamw_weight_decay=0.01, sft_weight=0, calibration=False,
           reference=reference, reward=reward, normalized=normalized, beam_normalization="eligible_children",
           proposal=(f"4 policy + {anchor} + eligible SASRec max + train target + uniform"
                     if method != "rt_grpo" else "8 fresh on-policy; one standardized logU ratio update"),
           residual_loss="SmoothL1 on centered residuals, beta=2" if balanced else None,
           omega_sampling="0.2 atom at 0 + 0.6 uniform + 0.2 atom at 1" if balanced else "uniform",
           validation_interval=interval, selection="Beam HV, then mean tail NDCG within 1e-4",
           evaluation_omegas=OMEGAS, evaluation_seed=42, smoke=smoke,
           input_manifest_sha256=inputs.manifest_sha256, shortlist_sha256=provenance["sha256"]))
    torch.manual_seed(SEED)
    ref = inputs.model.to(device).eval().requires_grad_(False)
    model = (AdaptiveTiger if balanced and method == "balanced_adaptive" else RTConditionalTiger)(ref).to(device).eval()
    conditioning = list(model.conditioning_parameters())
    special_ids = {id(p) for p in conditioning}
    backbone = [p for p in model.base.parameters() if id(p) not in special_ids]
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=5e-5),
                                  dict(params=conditioning, lr=3e-4)], weight_decay=.01)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    if len(dataset) != 131413:
        raise ValueError(f"Unexpected train size {len(dataset)}")
    schedule = _indices(len(dataset), batch_size, steps, SEED)
    omega_rng = torch.Generator(device=device).manual_seed(SEED)
    trie = EligibleTrie(inputs.tokens, device)
    val = validation_slice(inputs, 96, 96) if smoke else inputs.dm.val_dataloader()
    anchor_ids = shortlist["anchor"].to(device)
    teacher = shortlist["teacher_top"].to(device)
    train_time = eval_time = 0.
    best = None
    torch.cuda.reset_peak_memory_stats(device)
    with (dest / "steps.jsonl").open("x", buffering=1) as log:
        for step, indices in enumerate(schedule, 1):
            start = time.monotonic()
            batch = _move(collate(indices.tolist()), device)
            optimizer.zero_grad(set_to_none=True)
            if balanced:
                omega = sample_preferences(len(indices), device, omega_rng)
                loss = balanced_loss(model, ref, inputs, trie, batch, omega, teacher[indices], anchor_ids[indices])
                metrics = dict(omega_zero=int((omega == 0).sum()), omega_one=int((omega == 1).sum()),
                               examples=len(indices), peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            else:
                omega = torch.rand(len(indices), device=device, generator=omega_rng)
                loss, metrics = objective(model, ref, inputs, trie, batch, omega, method,
                                        teacher[indices], anchor_ids[indices] if normalized else anchor_ids)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            _sync(device)
            elapsed = time.monotonic() - start
            train_time += elapsed
            if smoke or step == 1 or step % 100 == 0:
                row = dict(step=step, loss=loss.item(), gradient_norm=grad.item(),
                           seconds=elapsed, training_seconds=train_time, **metrics)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(method, step, row["loss"], round(train_time, 2), flush=True)
            if step % (100 if balanced else 500) == 0 or step == steps or (balanced and step == 1):
                atomic_checkpoint(dest / "last.pt", model, step, method)
            if step % interval:
                continue
            digest = sha256_file(dest / "last.pt")
            start = time.monotonic()
            rows = evaluate_grid(inputs, model, val, run=method, split="validation", checkpoint=digest,
                                 output_dir=dest / f"step-{step}", seed=42, normalized=True)
            _sync(device)
            eval_time += time.monotonic() - start
            hv, tail = selection(rows)
            current = dict(best_step=step, checkpoint_sha256=digest, best_validation=rows,
                           beam_hv=hv, beam_tail_ndcg=tail)
            if best is None or hv > best["beam_hv"] + .0001 or (
                    abs(hv-best["beam_hv"]) <= .0001 and (tail or 0, hv) >
                    (best["beam_tail_ndcg"] or 0, best["beam_hv"])):
                best = current
                shutil.copyfile(dest / "last.pt", dest / "best.tmp")
                (dest / "best.tmp").replace(dest / "best.pt")
    if sha256_file(dest / "best.pt") != best["checkpoint_sha256"]:
        raise ValueError("Selected weights do not match validation")
    _write(dest / "result.json", dict(**best, seed=SEED, method=method, steps=steps,
           benchmark=dict(training_seconds=train_time, optimizer_step_seconds=train_time/steps,
                          evaluation_seconds=eval_time, calibration_seconds=0,
                          offline_shortlist_cpu_seconds=provenance["dense_preparation_seconds"],
                          gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))))
    if balanced and not smoke:
        model.load_state_dict(torch.load(dest / "best.pt", map_location=device, weights_only=True)["model"])
        rows = evaluate_grid(inputs, model, inputs.dm.test_dataloader(), run=method, split="test",
                             checkpoint=dest / "best.pt", output_dir=root / "test",
                             seed=42, normalized=True)
        if len(rows) != 2 * len(OMEGAS) or any(row["users"] != 22363 for row in rows):
            raise RuntimeError("Incomplete final evaluation")
        _write(dest / "complete.json", dict(method=method, test_points=len(rows), **best))


def main(args):
    device = torch.device("cuda")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One CUDA GPU required")
    if args.balanced and not args.normalized:
        raise ValueError("Balanced pilots require --normalized")
    methods = ("balanced_bias", "balanced_adaptive") if args.balanced else METHODS
    root = Path(args.output)
    root.mkdir(exist_ok=True, parents=True)
    inputs = load_inputs(read(args.config))
    inputs.teacher.to(device).eval().requires_grad_(False)
    inputs.novelty = inputs.novelty.to(device)
    inputs.dm.cfg = replace(inputs.dm.cfg, eval_batch_size=512, test_batch_size=512,
                            num_workers=0, persistent_workers=False)
    shortlist_path = Path(args.shortlist)
    loader = load_shortlist
    if args.normalized:
        from scripts.beauty_conditional.rt21_losses import load_rt21_shortlist
        loader = load_rt21_shortlist
    top, anchor, provenance = loader(inputs, shortlist_path.parent)
    shortlist = dict(teacher_top=top, anchor=anchor)
    shutil.copyfile(Path(read(args.config)["paths"]["output_root"]) / "manifest.json", root / "manifest.json")
    if args.phase in ("smoke", "train"):
        for method in methods:
            train(inputs, shortlist, provenance, method, root, args.phase == "smoke", device,
                  normalized=args.normalized, balanced=args.balanced, batch_size=args.batch_size)
        return
    if args.phase == "frozen":
        if not args.normalized:
            raise ValueError("This frozen control phase is specific to Pilot 2.1")
        alphas = sorted(set(ALPHAS) | {round(8*(1-w), 6) for w in OMEGAS})
        for split, data in [("validation", inputs.dm.val_dataloader()), ("test", inputs.dm.test_dataloader())]:
            evaluate_frozen(inputs, inputs.model.to(device).eval(), data, split=split, normalized=True,
                            checkpoint=read(args.config)["paths"]["tiger_checkpoint"], output_dir=root,
                            seed=42, temperatures=[1.0], alphas=alphas)
        return
    selected = {m: read(root / "training" / m / "result.json") for m in methods}
    for method, result in selected.items():
        path = root / "training" / method / "best.pt"
        settings = read(path.parent / "config.json")
        if settings.get("normalized", False) != args.normalized:
            raise ValueError("Requested evaluation does not match the training protocol")
        if result["steps"] != 8000 or sha256_file(path) != result["checkpoint_sha256"]:
            raise ValueError("Incomplete training or checkpoint mismatch")
        if method == "balanced_adaptive":
            from scripts.beauty_conditional.rt_balanced import AdaptiveTiger
            model = AdaptiveTiger(inputs.model).to(device).eval()
        else:
            model = RTConditionalTiger(inputs.model).to(device).eval()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
        evaluate_grid(inputs, model, inputs.dm.test_dataloader(), run=method, split="test",
                      checkpoint=path, output_dir=root/"test", seed=42, normalized=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--shortlist", required=True)
    p.add_argument("--normalized", action="store_true", help="Run the static-novelty Pilot 2.1 protocol")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--phase", choices=["smoke", "train", "test", "frozen"], required=True)
    main(p.parse_args())

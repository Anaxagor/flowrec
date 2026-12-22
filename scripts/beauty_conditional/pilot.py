"""One-GPU Beauty LOO pilot. Smoke uses validation only. Locked test is a separate phase."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import time


def budget_steps(seconds, runs, grid_seconds, setup_seconds, step_seconds, opportunities, cap):
    """Common per-run optimizer budget retaining validation opportunities and one locked test."""
    spare = seconds / runs - setup_seconds - (opportunities + 1) * grid_seconds
    steps = min(cap, math.floor(spare / max(step_seconds, 1e-6)))
    return max(0, steps // opportunities * opportunities)


def select_formulation(rows, tolerance):
    if {r["formulation"] for r in rows} != {"F1", "F2", "F3"} or len(rows) != 3:
        raise ValueError("Selection requires all three completed Stage 1 validations")
    best_hv = max(r["beam_hv"] for r in rows)
    return max((r for r in rows if r["beam_hv"] >= best_hv - tolerance),
               key=lambda r: (r["beam_tail_ndcg"], r["beam_hv"]))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def validation_slice(inputs, limit, batch_size):
    """A fixed prefix of validation users solely for smoke timing."""
    from torch.utils.data import DataLoader, Subset
    ds, collate = inputs.dm._loader_parts(inputs.dm.val_dataset, inputs.dm._make_collator())
    return DataLoader(Subset(ds, range(min(limit, len(ds)))), batch_size=batch_size,
                      num_workers=0, collate_fn=collate)


def conditioning_overlap(rows):
    import pandas as pd
    points = {r["omega"]: r for r in rows if r["decoder"] == "beam"}
    def endpoint(point):
        frame = pd.read_parquet(Path(point["directory"])/"recommendations.parquet",
                                columns=["user_id","rank","item_id"])
        return frame.pivot(index="user_id", columns="rank", values="item_id").sort_index()
    left, right = endpoint(points[0.]), endpoint(points[1.])
    if not left.index.equals(right.index) or left.shape[1] != 10 or left.shape != right.shape:
        raise ValueError("Incompatible endpoint users or recommendation counts")
    replaced = sum(len(set(x)-set(y)) for x,y in zip(left.to_numpy(), right.to_numpy()))
    return dict(users=len(left), fraction_top10_replaced=replaced/(10*len(left)),
                fraction_ranks_changed=float((left.to_numpy()!=right.to_numpy()).mean()))


def run(args):
    import torch
    from scripts.beauty_conditional.inputs import load_inputs
    from scripts.beauty_conditional.evaluate import evaluate_frozen, evaluate_grid
    from scripts.beauty_conditional.train import train_run, load_checkpoint, model_preflight

    cfg = read(args.config)
    protocol = read(args.protocol)
    root = Path(cfg["paths"]["output_root"]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    cuda = args.device == "cuda"
    if cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("One visible CUDA device required")
    if args.phase != "cpu-smoke" and not cuda:
        raise ValueError("Production / GPU benchmark requires CUDA")
    baseline = str(Path(cfg["paths"]["tiger_checkpoint"]).resolve())
    p = protocol
    inputs = load_inputs(cfg)
    inputs.model.to(args.device).eval()
    batch = p["benchmark_batch_size"]
    eval_batch = p["eval_batch_size"]
    inputs.dm.cfg = replace(inputs.dm.cfg, eval_batch_size=eval_batch, test_batch_size=eval_batch,
                            num_workers=0, persistent_workers=False)
    def train(name, form, method, seed, steps, interval, *, fixed=None, smoke=False):
        directory = root / ("gpu_smoke" if smoke and cuda else "cpu_smoke" if smoke else "training") / name
        kw = dict(formulation=form, method=method, seed=seed, steps=steps,
                  batch_size=batch if not smoke or cuda else min(batch, 4), validate_every=interval,
                  group_size=p["candidate_group_size"], lr=p["lr"], hv_tolerance=p["hv_tie_absolute"], validation_seed=p["validation_seed"],
                  calibration_seed=p["calibration_seed"], fixed_omega=fixed, device=args.device,
                  eval_batch_size=eval_batch, validation_limit=(16 if cuda else 2) if smoke else None)
        if (directory/"result.json").exists():
            return read(directory/"result.json")
        # Each run begins from identical pristine TIGER parameters.
        train_inputs = copy.copy(inputs)
        return train_run(train_inputs, directory, **kw)

    if args.phase in ("cpu-smoke", "gpu-smoke"):
        short = validation_slice(inputs, p["benchmark_users"] if cuda else 2, eval_batch)
        bench = root / ("gpu_smoke" if cuda else "cpu_smoke")
        bench.mkdir(exist_ok=True, parents=True)
        model_preflight(inputs, bench/'model_preflight.json', device=args.device)
        rows = evaluate_frozen(inputs, inputs.model, short, split="validation",
                               checkpoint=baseline, output_dir=bench/"frozen", temperatures=[1],
                               alphas=[0], seed=p["validation_seed"])
        timings = {}
        for form, method in [("F1","db"),("F2","db"),("F3","db"),("F2","vargrad"),
                             ("F2","grpo"),("F2","prefix_ce"),("F2","item_ce")]:
            name = form+"_"+method
            start = time.monotonic()
            result = train(name, form, method, 42, p["benchmark_steps"] if cuda else 1,
                           p["benchmark_steps"] if cuda else 1, smoke=True)
            timings[name] = dict(seconds=time.monotonic()-start, benchmark=result.get("benchmark", {}))
        write(bench/"benchmark.json", dict(device=torch.cuda.get_device_name() if cuda else "cpu",
               frozen=rows, train=timings, smoke=True))
        return
    if args.phase == "frozen-validation":
        evaluate_frozen(inputs, inputs.model, inputs.dm.val_dataloader(), split="validation",
                        checkpoint=baseline, output_dir=root, seed=p["validation_seed"],
                        temperatures=p["temperature_grid"], alphas=p["rerank_alpha_grid"])
        return

    lock_path = root/"training_budget.json"
    if not lock_path.is_file():
        if args.steps is None or args.steps <= 0 or args.steps > p["max_steps"]:
            raise ValueError("Freeze measured GPU step budget via --steps")
        if args.steps % p["validation_opportunities"]:
            raise ValueError("Step budget must divide evenly into validation opportunities")
        if not (root/"gpu_smoke"/"benchmark.json").exists():
            raise ValueError("GPU benchmark missing")
        write(lock_path, dict(steps=args.steps, opportunities=p["validation_opportunities"],
                              batch_size=batch, group_size=p["candidate_group_size"],
                              eval_batch_size=eval_batch, validation_seed=p["validation_seed"]))
    lock = read(lock_path)
    if args.steps is not None and args.steps != lock["steps"]:
        raise ValueError("Refusing to change an existing budget")
    steps = lock["steps"]
    interval = steps//lock["opportunities"]
    if args.phase == "stage1":
        rows = []
        for form in ("F1","F2","F3"):
            result = train(form, form, "db", p["stage1_seed"], steps, interval)
            rows.append(dict(formulation=form, **{k:result[k] for k in (
                "beam_hv","beam_tail_ndcg","best_checkpoint","best_step")}))
        winner = select_formulation(rows, p["hv_tie_absolute"])
        sensitivity = {r["formulation"]: conditioning_overlap(read(root/"training"/r["formulation"]/"result.json")["best_validation"]) for r in rows}
        threshold = p["min_endpoint_rank_change_fraction"]
        write(root/"conditioning_check.json", dict(formulations=sensitivity, threshold=threshold,
              stage2_ready=any(x["fraction_ranks_changed"] >= threshold for x in sensitivity.values())))
        write(root/"formulation.json", dict(winner=winner, candidates=rows, selection_split="validation"))
        return
    selection = read(root/"formulation.json")
    form = selection["winner"]["formulation"]
    if args.phase == "stage2":
        if not read(root/"conditioning_check.json")["stage2_ready"]:
            raise ValueError("Inspect sensitivity across omega before Stage 2")
        for method in ("item_ce","prefix_ce","db","vargrad","grpo"):
            train("M_"+method, form, method, p["stage2_seed"], steps, interval)
        for fixed in (.2,.8):
            train(f"vargrad_{fixed}", form, "vargrad", p["stage2_seed"], steps, interval, fixed=fixed)
        return
    assert args.phase == "test"
    loader = inputs.dm.test_dataloader()
    if not args.only_trained_test:
        evaluate_frozen(inputs, inputs.model, loader, split="test", checkpoint=baseline,
                    output_dir=root, temperatures=p["temperature_grid"],
                    alphas=p["rerank_alpha_grid"], seed=p["validation_seed"])
    for receipt in sorted((root/"training").glob("*/result.json")):
        result = read(receipt)
        path = receipt.parent/"best.pt"
        from flowrec.evaluation.topk_recommendations import sha256_file
        if sha256_file(path) != result["checkpoint_sha256"]:
            raise ValueError("Test checkpoint and validation SHA differ")
        model = load_checkpoint(copy.deepcopy(inputs.model), path, device=args.device)
        fixed = result.get("fixed_omega")
        evaluate_grid(inputs, model, loader, run=receipt.parent.name, split="test",
                      checkpoint=path, output_dir=root/"test", omegas=[fixed] if fixed is not None
                      else p["omega_grid"], seed=p["validation_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--protocol", default="pilot.json")
    parser.add_argument("--phase", choices=("cpu-smoke","gpu-smoke","frozen-validation","stage1","stage2","test"), required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--only-trained-test", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    run(parser.parse_args())

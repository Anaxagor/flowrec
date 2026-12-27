"""Full-epoch Beauty Pareto comparison with validation-only selection and durable epoch snapshots."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.pareto_cache import LABELS, identity, targets
from scripts.beauty_conditional.pareto_pilot import components, evaluate
from scripts.beauty_conditional.train import ConditionalTiger, EligibleTrie, _indices, _move, _norm, _write
from scripts.mor_amazon.inputs import load_inputs
from scripts.beauty_conditional.omega_heads import MultiHeadTiger
from scripts.beauty_conditional.rt_model import RTConditionalTiger, evaluate_grid
from scripts.beauty_conditional.train import dense_target, teacher_scores, unique_history, selection
from scripts.mor_amazon.train import (
    BASE_LR, IMPROVEMENT, TIE, _lock, _save, select_epoch, epoch_keys,
)

BATCH, MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 2048, 10, 500, 5


def epoch_rows(n, seed, epoch):
    generator = torch.Generator().manual_seed(epoch_keys(seed, epoch)[0])
    return torch.randperm(n, generator=generator).split(BATCH)


def stopping(history, initial_hv):
    peak, stale = initial_hv, 0
    for row in history:
        if row["beam_hv"] > peak + IMPROVEMENT:
            peak, stale = row["beam_hv"], 0
        elif row["epoch"] > MIN_EPOCHS:
            stale += 1
    return len(history) >= MAX_EPOCHS or stale >= PATIENCE

CELLS = [("survival", "prefix_ce"), ("depth", "prefix_ce"),
         ("survival", "db"), ("depth", "db"), (None, "sft")]
SEEDS = (42, 43, 44)
GRID = (0., .25, .5, .75, 1.)


def train_cell(inputs, trie, collate, cache, validate, path, seed, reward, method, device, smoke,
               fixed_omega=None, reference_lambda=None, multihead=False):
    classic = reward in ("F1", "linear")
    if reward == "linear":
        from scripts.beauty_conditional.linear_reward import linear_target
    torch.manual_seed(seed)  # Pair initial weights across all arms.
    if multihead:
        model = MultiHeadTiger(inputs.model, len(GRID))
    elif classic:
        model = RTConditionalTiger(inputs.model)
    else:
        model = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False)
    model = model.to(device).eval()
    if classic:
        novelty = inputs.novelty[1:].to(device)
    params = list(model.parameters())
    if not all(p.requires_grad for p in params):
        raise RuntimeError("The complete TIGER backbone must be trainable")
    opt = torch.optim.AdamW(params, lr=BASE_LR["tiger"], weight_decay=.01)
    n = len(cache)

    def loss_pair(idx, check=False):
        data = collate(idx.tolist())
        if not torch.equal(data["example_indices"], idx):
            raise RuntimeError("Cache and training batch order differ")
        batch = _move(data, device)
        if classic:
            batch["omega"] = torch.rand(len(idx), device=device)
            if fixed_omega is not None:
                # Preserve the joint run's RNG schedule for trajectory sampling.
                batch["omega"].fill_(fixed_omega)
            elif multihead:
                # Equal probability per anchor. Share the same omega between SFT and the teacher.
                batch["omega"] = torch.tensor(GRID, device=device)[(batch["omega"] * len(GRID)).long()]
            scores = teacher_scores(inputs.teacher, batch)
            history = unique_history(batch)
            if reward == "linear":
                q = linear_target(scores, novelty, history, batch["omega"])
            else:
                q = dense_target(scores, novelty, history, batch["omega"], "F1")
            return components(model, trie, batch, q, method, check)
        q = targets(cache[idx.numpy(), LABELS.index(reward)], device) if reward else None
        return components(model, trie, batch, q, method, check)

    meta = dict(seed=seed, reward=reward, method=method, config=sha256_file(path.parents[1] / "config.json"))
    if fixed_omega is not None:
        meta["fixed_omega"] = fixed_omega
    if multihead:
        meta["head_anchors"] = list(GRID)
    latest = path / "last.pt"
    history = []
    step = 0
    lam = 0.
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise RuntimeError("Incompatible checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, step, lam = state["history"], state["step"], state["lambda_aux"]
        del state
    elif reference_lambda is not None:
        lam = reference_lambda
        with torch.no_grad():
            loss_pair(epoch_rows(n, seed, 1)[0][:32], check=True)
        _write(path / "calibration.json", dict(source="joint_prefix_ce", lambda_aux=lam))
    elif reward:
        torch.manual_seed(1742)
        norms = []
        calibration = _indices(n, 32 if smoke else BATCH, 1 if smoke else 5, 1742)
        for idx in calibration:
            sft, aux = loss_pair(idx, True)
            norms.append(dict(sft=_norm(sft, params, True), aux=_norm(aux, params)))
        lam = sum(g["sft"] for g in norms) / sum(g["aux"] for g in norms)
        _write(path / "calibration.json", dict(seed=1742, rho=1., norms=norms, lambda_aux=lam,
                                               rows=[i.tolist() for i in calibration]))
    print("training", path, "lambda", lam, "completed epochs", len(history), flush=True)
    initial_hv = json.loads((path.parents[1] / "initial/validation-0.json").read_text())["beam_hv"]
    while not (len(history) >= 1 if smoke else stopping(history, initial_hv)):
        epoch = len(history) + 1
        torch.manual_seed(epoch_keys(seed, epoch)[1])
        batches = epoch_rows(n, seed, epoch)
        if smoke:
            batches = batches[0].split(37)
        start = time.monotonic()
        seen = 0
        with (path / f"epoch-{epoch}.jsonl").open("w", buffering=1) as log:
            for pos, idx in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                sft, aux = loss_pair(idx)
                total = sft + lam * aux
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
                opt.step()
                step += 1
                seen += len(idx)
                row = dict(epoch=epoch, batch=pos, step=step, seen=seen, sft=sft.item(), auxiliary=aux.item(),
                           loss=total.item(), grad=norm.item(), seconds=time.monotonic()-start)
                print(json.dumps(row, allow_nan=False), file=log)
                if pos == 1 or pos % 32 == 0 or pos == len(batches):
                    print(path.name, row, flush=True)
        if seen != n:
            raise RuntimeError("Incomplete epoch")
        checkpoint = path / f"epoch-{epoch}.pt"
        payload = dict(meta=meta, step=step, epoch=epoch, model=model.state_dict(), lambda_aux=lam)
        # Reuse an existing validation only when it belongs to identical weights.
        if checkpoint.is_file():
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if saved["meta"] != meta or saved["step"] != step:
                raise RuntimeError("Interrupted epoch has incompatible weights")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            del saved
        else:
            _save(checkpoint, dict(payload, optimizer=opt.state_dict()))
        # Evaluator returns NumPy scalars. Keep the restart file weights_only compatible.
        validation = json.loads(json.dumps(validate(model, path, step, checkpoint), allow_nan=False))
        history.append(dict(epoch=epoch, step=step, train_rows=seen, beam_hv=validation["beam_hv"],
                            beam_tail_ndcg=validation["tail_ndcg"], validation=validation))
        _save(latest, dict(payload, history=history, optimizer=opt.state_dict()))
        _write(path / "history.json", history)
        print("validated epoch", epoch, path, "selected", select_epoch(history)["epoch"], flush=True)
    best = select_epoch(history)
    source = path / f"epoch-{best['epoch']}.pt"
    if sha256_file(source) != best["validation"]["checkpoint"]:
        raise RuntimeError("Selected checkpoint differs from its evaluated weights")
    shutil.copyfile(source, path / "best.pt.tmp")
    (path / "best.pt.tmp").replace(path / "best.pt")
    result = dict(meta=meta, epochs=len(history), steps=step, lambda_aux=lam, best=best, final=history[-1])
    _write(path / "result.json", result)
    return result


def run(args):
    inputs = load_inputs("beauty", "tiger", args.root)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = 64 if args.smoke else len(dataset)
    fixed = args.fixed_omega
    paired = fixed is not None or args.multihead
    grid = GRID if fixed is None else (fixed,)
    ref_lambda = None
    cells = CELLS
    if args.classic:
        inputs.teacher.to(args.device).eval().requires_grad_(False)
        cells = [("F1", "db"), ("F1", "prefix_ce")]
        if paired:
            cells = [("linear" if args.linear else "F1", "prefix_ce")]
        manifest, cache = None, range(n)
    else:
        ranks = args.cache / "ranks.npy"
        manifest = json.loads((args.cache / "manifest.json").read_text())
        if manifest["identity"] != identity(inputs, n) or sha256_file(ranks) != manifest["file_sha256"]:
            raise RuntimeError("Cache provenance mismatch")
        cache = np.load(ranks, mmap_mode="r")
        if cache.shape != (n, 2, len(inputs.tokens)) or cache.dtype != np.uint16:
            raise ValueError("Invalid cache")
    trie = EligibleTrie(inputs.tokens, args.device)
    raw = inputs.dm.val_dataloader()
    size = 8 if args.smoke else len(raw.dataset)
    val = DataLoader(raw.dataset, sampler=range(size), collate_fn=raw.collate_fn,
                     batch_size=512, num_workers=0)
    pop = pd.read_parquet(args.root / "inputs/beauty/item_features.parquet").set_index("item_id").pop_train
    seeds = [42] if args.smoke or paired else list(SEEDS)
    out = args.output.resolve()
    config = dict(dataset="beauty", backbone="tiger", seeds=seeds, cells=[list(x) for x in cells],
                  min_epochs=MIN_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE, improvement=IMPROVEMENT,
                  hv_tolerance=TIE, batch_size=BATCH, group_size=8, lr=BASE_LR["tiger"], weight_decay=.01,
                  clip=.5, objective="SFT + lambda * auxiliary", rho=1, calibration_seed=1742,
                  calibration_batches=5, calibration_batch_size=BATCH, dropout=False, conditional=False,
                  optimizer="AdamW", train_rows=n, validation_rows=size, beam_width=10, split="validation",
                  epoch_rng="2*(1000*seed+epoch) + [0:shuffle,1:sampling]",
                  normalization="eligible_children", cache=manifest, smoke=args.smoke,
                  source={file.name:sha256_file(file) for file in (
                      Path(__file__), Path(__file__).with_name("pareto_pilot.py"),
                      Path("scripts/mor_amazon/train.py"), Path("scripts/beauty_conditional/evaluate.py"))})
    if args.classic:
        config.update(conditional=True, omega_train="uniform per history", omega_validation=list(grid),
                      tau=8, input_manifest=inputs.manifest_sha256, reward="(S^w V^(1-w))^8")
    if args.linear:
        config["reward"] = "(w*S + (1-w)*V)^8"
        module = Path(__file__).with_name("linear_reward.py")
        config["source"][module.name] = sha256_file(module)
    if paired:
        ref = args.joint_reference
        cfg = json.loads((ref / "config.json").read_text())
        for key in ("dataset", "backbone", "input_manifest", "batch_size", "lr", "group_size",
                    "smoke", "objective", "tau", "beam_width", "normalization", "train_rows"):
            if cfg[key] != config[key]:
                raise ValueError(f"Different reference setting: {key}")
        source = ref / "seed-42/F1_prefix_ce/result.json"
        record = json.loads(source.read_text())
        if record["meta"]["config"] != sha256_file(ref / "config.json"):
            raise ValueError("Reference config mismatch")
        ref_lambda = float(record["lambda_aux"])
        if not np.isfinite(ref_lambda) or ref_lambda <= 0:
            raise ValueError("Invalid reference lambda")
        config.update(lambda_aux=ref_lambda, calibration_batches=0,
                      reference_result_sha256=sha256_file(source), lambda_source=str(source.resolve()))
        if args.multihead:
            config.update(omega_train="uniform over anchors per history", head_anchors=list(GRID),
                          conditioning="independent output projections, linear logit interpolation")
            module = Path(__file__).with_name("omega_heads.py")
            config["source"][module.name] = sha256_file(module)
        else:
            config.update(omega_train=fixed, conditioner_init_seed=42)
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text()) != config:
            raise RuntimeError("Refusing to mix different training configurations")
    else:
        _write(out / "config.json", config)

    def validate(model, directory, step, checkpoint):
        if args.classic and step:
            rows = evaluate_grid(inputs, model, val, run=f"step-{step}", split="validation",
                                 checkpoint=checkpoint, output_dir=directory, omegas=grid,
                                 decoders=("beam",), normalized=True)
            hv, tail = selection(rows)
            assert all(row["users"] == size for row in rows)
            result = dict(beam_hv=hv, tail_ndcg=tail, checkpoint=rows[0]["checkpoint"], points=rows)
            _write(directory / f"validation-{step}.json", result)
            print("validation", step, "HV", hv, flush=True)
            return result
        return evaluate(inputs, model, val, pop, directory, step, checkpoint)

    if not (out / "initial/validation-0.json").exists():
        base = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(args.device).eval()
        validate(base, out / "initial", 0, "SFT-" + inputs.manifest_sha256)
        del base
    finished = []
    for seed in seeds:
        for reward, method in cells:
            name = f"{reward}_{method}" if reward else "sft"
            path = out / f"seed-{seed}" / name
            path.mkdir(parents=True, exist_ok=True)
            _write(out / "status.json", dict(current=str(path), completed=finished))
            result = path / "result.json"
            if not result.exists():
                train_cell(inputs, trie, collate, cache, validate, path, seed, reward, method, args.device, args.smoke,
                           fixed_omega=fixed, reference_lambda=ref_lambda, multihead=args.multihead)
            record = json.loads(result.read_text())
            if sha256_file(path / "best.pt") != record["best"]["validation"]["checkpoint"]:
                raise RuntimeError("Broken best checkpoint")
            if args.multihead:
                # Midpoints are held out from training, early stopping and model selection.
                best = record["best"]
                model = MultiHeadTiger(inputs.model, len(GRID))
                state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state["model"])
                model.to(args.device).eval()
                mid = [(a + b)/2 for a, b in zip(GRID, GRID[1:])]
                rows = evaluate_grid(inputs, model, val, run=f"step-{best['step']}", split="validation",
                                     checkpoint=path / "best.pt", output_dir=path, omegas=mid,
                                     decoders=("beam",), normalized=True)
                assert [p["omega"] for p in rows] == mid
                assert all(p["users"] == size and p["checkpoint"] == best["validation"]["checkpoint"]
                           for p in rows)
                _write(path / "interpolation.json", dict(epoch=best["epoch"], points=rows))
            finished.append(record)
            _write(out / "summary.json", finished)
    _write(out / "status.json", dict(current=None, completed=finished))
    print("Completed", len(finished), "training runs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--classic", action="store_true")
    p.add_argument("--linear", action="store_true", help="Mix raw S and V before applying tau=8")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--multihead", action="store_true")
    modes.add_argument("--fixed-omega", type=float, choices=(0., 1.))
    p.add_argument("--joint-reference", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    paired = args.multihead or args.fixed_omega is not None
    if paired != (args.joint_reference is not None) or (paired and not args.classic):
        p.error("Use --multihead or --fixed-omega with --classic and --joint-reference")
    if args.linear and not args.multihead:
        p.error("--linear requires --multihead")
    if not args.classic and args.cache is None:
        p.error("--cache is required for Pareto training")
    with _lock(args.output):
        run(args)

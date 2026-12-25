"""Matched Beauty pilot. No preference inputs, no test inference, full-vocabulary Beam-10."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from flowrec.data.indexed_batches import create_indexed_parts
from flowrec.evaluation.topk_recommendations import sha256_file
from scripts.beauty_conditional.evaluate import Evaluator
from scripts.beauty_conditional.pareto_cache import LABELS, identity, targets
from scripts.beauty_conditional.train import (
    ConditionalTiger, EligibleTrie, _indices, _move, _norm, _write, eligible_mask,
    selection, unique_history, weighted_sft,
)
from scripts.mor_amazon.inputs import load_inputs


def components(model, trie, batch, q, loss, check=False):
    paths = batch["target_token_ids"][:, None]
    if q is not None:
        items = torch.multinomial(q, 8, replacement=True) + 1
        paths = torch.cat([paths, trie.tokens[items]], dim=1)
    logits = model.candidate_token_logits(batch, candidate_token_ids=paths)
    sft = weighted_sft(logits[:, 0], batch["target_token_ids"], batch["target_token_mask"],
                       logits.new_ones(len(paths)))
    if q is None:
        return sft, sft.new_zeros(())
    history = unique_history(batch)
    lp, truth, ce = trie.transitions(logits[:, 1:], items, history, q)
    if check:
        torch.testing.assert_close(q > 0, eligible_mask(history, trie.n))
        torch.testing.assert_close(truth.sum(-1).exp(), q.gather(1, items - 1), rtol=1e-10, atol=1e-14)
    return sft, (lp - truth).square().mean() if loss == "db" else ce.mean()


@torch.no_grad()
def evaluate(inputs, model, loader, pop, directory, step, checkpoint):
    print("validation", directory.name, step, flush=True)
    ev = Evaluator(inputs, model, loader, run=f"step-{step}", split="validation",
                   checkpoint=checkpoint, output_dir=directory, seed=42, normalized=True)
    row = ev.point("beam")
    folder = Path(row["directory"])
    rec = pd.read_parquet(folder / "recommendations.parquet", columns=["item_id", "in_history"])
    users = pd.read_parquet(folder / "users.parquet", columns=["ndcg"])
    if rec.in_history.any() or len(rec) != 10 * len(users) or len(users) != len(loader.sampler):
        raise RuntimeError("Validation coverage or history mask mismatch")
    hv, tail = selection([row])
    row.update(step=step, hr=float((users.ndcg > 0).mean()), arp=float(pop.loc[rec.item_id].mean()),
               coverage=rec.item_id.nunique() / len(pop), beam_hv=hv)
    print(directory.name, step, {k: row[k] for k in ("users", "ndcg", "novelty", "hr", "coverage", "arp")},
          flush=True)
    _write(directory / f"validation-{step}.json", row)
    return row


def train(inputs, trie, collate, cache, schedule, calibration, validate, out, reward, method, device, rho):
    name = f"{reward}_{method}" if reward else "sft"
    folder = out / name
    folder.mkdir()
    model = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(device).eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5, weight_decay=.01)

    def forward(idx, check=False):
        batch = _move(collate(idx.tolist()), device)
        q = targets(cache[idx.numpy(), LABELS.index(reward)], device) if reward else None
        return components(model, trie, batch, q, method, check)

    norms = []
    lam = 0.
    if reward:
        torch.manual_seed(1742)
        for idx in calibration:
            sft, aux = forward(idx, True)
            norms.append(dict(sft=_norm(sft, parameters, True), aux=_norm(aux, parameters)))
        lam = rho * sum(row["sft"] for row in norms) / sum(row["aux"] for row in norms)
    _write(folder / "calibration.json", dict(grad_norms=norms, lambda_aux=lam))
    print("training", name, "lambda", lam, flush=True)
    torch.manual_seed(42)
    validations = []
    start = time.monotonic()
    with (folder / "train.jsonl").open("x", buffering=1) as log:
        for step, idx in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            sft, aux = forward(idx)
            total = sft + lam * aux
            total.backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters, .5, error_if_nonfinite=True)
            optimizer.step()
            row = dict(step=step, sft=sft.item(), aux=aux.item(), total=total.item(), grad=grad.item(),
                       elapsed=time.monotonic() - start)
            print(json.dumps(row, allow_nan=False), file=log)
            if step == 1 or step % 128 == 0:
                print(name, row, flush=True)
            if step % 512 == 0 or step == len(schedule):
                checkpoint = folder / f"step-{step}.pt"
                torch.save(dict(model=model.state_dict(), conditional=False, step=step, seed=42,
                                reward=reward, method=method, lambda_aux=lam), checkpoint)
                validations.append(validate(model, folder, step, checkpoint))
    limit = max(v["beam_hv"] for v in validations) - .0001
    best = max((v for v in validations if v["beam_hv"] >= limit),
               key=lambda v: (v["tail_ndcg"] if v["tail_ndcg"] is not None else -1, v["beam_hv"], -v["step"]))
    result = dict(name=name, lambda_aux=lam, best=best, final=validations[-1])
    _write(folder / "result.json", result)
    return result


def run(args):
    inputs = load_inputs("beauty", "tiger", args.root)
    dataset, collate = create_indexed_parts(inputs.dm, None)
    n = 64 if args.smoke else len(dataset)
    cache_file = args.cache / "ranks.npy"
    manifest = json.loads((args.cache / "manifest.json").read_text())
    if manifest["identity"] != identity(inputs, n) or sha256_file(cache_file) != manifest["file_sha256"]:
        raise RuntimeError("Cache identity/checksum mismatch")
    cache = np.load(cache_file, mmap_mode="r")
    if cache.shape != (n, 2, len(inputs.tokens)) or cache.dtype != np.uint16:
        raise ValueError("Invalid cache shape or type")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    steps = 1 if args.smoke else 1024
    schedule = _indices(n, 32, steps, 42)
    calibration = _indices(n, 32, 1 if args.smoke else 5, 1742)
    raw = inputs.dm.val_dataloader()
    size = 8 if args.smoke else len(raw.dataset)
    val = DataLoader(raw.dataset, sampler=range(size), collate_fn=raw.collate_fn,
                     batch_size=512, num_workers=0)
    pop = pd.read_parquet(args.root / "inputs/beauty/item_features.parquet").set_index("item_id").pop_train
    cells = [(r, m) for m in ("db", "prefix_ce") for r in LABELS]
    if args.rho == 1:
        cells.append((None, "sft"))
    np.save(out / "schedule.npy", torch.stack(schedule).numpy())
    _write(out / "config.json", dict(cache=manifest, seed=42, steps=steps, batch_size=32, group_size=8,
                                    calibration_seed=1742, calibration=[i.tolist() for i in calibration],
                                    exact_rho=args.rho, lr=3e-5, weight_decay=.01, max_grad_norm=.5,
                                    dropout=False, conditional=False, alpha=1, cells=cells, smoke=args.smoke,
                                    split="validation", size=size, eval_batch_size=512, beam_width=10,
                                    normalization="eligible_children", hv_tolerance=.0001, validate_every=512,
                                    source=sha256_file(__file__), schedule=sha256_file(out / "schedule.npy")))

    def validate(model, directory, step, checkpoint):
        return evaluate(inputs, model, val, pop, directory, step, checkpoint)

    trie = EligibleTrie(inputs.tokens, args.device)
    result = dict(runs=[])
    if args.rho == 1:
        base = ConditionalTiger(copy.deepcopy(inputs.model), conditional=False).to(args.device).eval()
        result["initial"] = validate(base, out / "initial", 0, "SFT-" + inputs.manifest_sha256)
        del base
    for reward, method in cells:
        result["runs"].append(train(inputs, trie, collate, cache, schedule, calibration, validate,
                                    out, reward, method, args.device, args.rho))
        _write(out / "summary.json", result)
    print("completed", len(cells), "runs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rho", type=float, choices=(.5, 1., 2.), default=1.,
                   help="Auxiliary gradient ratio. Only the main run (1) repeats the controls.")
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
